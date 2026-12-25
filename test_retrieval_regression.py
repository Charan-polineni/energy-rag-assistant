import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from retrieval_regression import compare_indexes
from source_index import SourceIndex


class RetrievalRegressionTests(unittest.TestCase):
    def test_equal_aggregate_scores_can_hide_a_loss(self):
        before = SourceIndex({"a.txt": "wind rotor", "b.txt": "solar output"})
        after = SourceIndex({"a.txt": "blade oscillation", "b.txt": "solar output photovoltaic"})
        labels = {"rotor": "a.txt", "photovoltaic": "b.txt"}
        report = compare_indexes(before, after, labels, after_aliases={"photovoltaic": ("solar",)})
        self.assertEqual(report["before_hit_rate"], 0.5)
        self.assertEqual(report["after_hit_rate"], 0.5)
        self.assertEqual(report["lost_sources"][0]["query"], "rotor")
        self.assertEqual(report["gained_sources"][0]["query"], "photovoltaic")

    def test_rank_and_cutoff(self):
        before = SourceIndex({"a": "pump pressure", "b": "weather"})
        after = SourceIndex({"a": "pump pressure", "b": "weather"})
        report = compare_indexes(before, after, {"pump": "a"}, k=1)
        self.assertEqual(report["queries"][0]["before_rank"], 1)
        self.assertEqual(report["lost_sources"], [])

    def test_invalid_labels_and_k(self):
        index = SourceIndex({})
        for labels in ({}, [], {"": "a"}, {"q": ""}, {"q": 3}):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                compare_indexes(index, index, labels)
        for k in (0, -1, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare_indexes(index, index, {"q": "a"}, k=k)

    def test_demo_cli_reports_loss_and_exits_one(self):
        script = Path(__file__).with_name("retrieval_regression.py")
        result = subprocess.run([sys.executable, str(script), "--demo"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["before_hit_rate"], 0.8)
        self.assertEqual(report["after_hit_rate"], 0.8)
        self.assertEqual([r["query"] for r in report["lost_sources"]], ["rotor vibration"])
        self.assertEqual([r["query"] for r in report["gained_sources"]], ["photovoltaic production"])

    def test_local_corpora_cli(self):
        script = Path(__file__).with_name("retrieval_regression.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("before", "after"):
                (root / name).mkdir()
                (root / name / "pump.txt").write_text("pump pressure", encoding="utf-8")
            labels = root / "labels.json"
            labels.write_text(json.dumps({"pump pressure": "pump.txt"}), encoding="utf-8")
            result = subprocess.run([sys.executable, str(script), "--baseline-dir", str(root / "before"),
                                     "--candidate-dir", str(root / "after"), "--labels", str(labels)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["lost_sources"], [])


if __name__ == "__main__":
    unittest.main()
