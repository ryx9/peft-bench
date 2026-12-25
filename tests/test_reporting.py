import tempfile
import unittest
from pathlib import Path

from peft_bench.methods import ALL_METHODS
from peft_bench.reporting import aggregate, build_report


class TestReporting(unittest.TestCase):
    def test_aggregate_all_methods_matches_repo_artifacts(self):
        res = aggregate(runs_dir="artifacts/runs", out_dir=None)
        self.assertEqual(res["methods"], list(ALL_METHODS))
        self.assertEqual(res["planned_runs"], 10)
        self.assertEqual(res["completed_runs"], 10)
        self.assertEqual(res["missing_planned_runs"], [])
        self.assertEqual(len(res["split_manifest_hashes"]), 1)

    def test_aggregate_subset_of_methods(self):
        res = aggregate(runs_dir="artifacts/runs", out_dir=None, methods=["lora", "qlora"])
        self.assertEqual(res["methods"], ["lora", "qlora"])
        self.assertEqual(res["planned_runs"], 4)
        self.assertEqual(res["completed_runs"], 4)
        self.assertEqual(set(res["aggregates_by_method"].keys()), {"lora", "qlora"})

    def test_build_report_writes_expected_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "registry"
            rep = Path(tmp) / "reports"
            res = build_report(
                runs_dir="artifacts/runs",
                registry_dir=reg,
                reports_dir=rep,
                methods=["qlora", "ia3"],
            )
            self.assertEqual(res["completed_runs"], 4)
            self.assertTrue((reg / "runs.json").exists())
            self.assertTrue((reg / "metrics.json").exists())
            self.assertTrue((reg / "results.csv").exists())
            self.assertTrue((rep / "report.md").exists())
            self.assertTrue((rep / "results.json").exists())
            self.assertTrue((rep / "tables" / "summary_aggregates.csv").exists())
            text = (rep / "report.md").read_text(encoding="utf-8")
            self.assertIn("4/4", text)


if __name__ == "__main__":
    unittest.main()
