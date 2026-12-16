"""Regression checks for the documented command-line demo."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


DEMO = Path(__file__).resolve().with_name("demo.py")


class DemoTests(unittest.TestCase):
    def run_demo(self, *args):
        return subprocess.run(
            [sys.executable, str(DEMO), *args], capture_output=True, text=True
        )

    def test_matching_query_outputs_cited_json(self):
        result = self.run_demo("pump pressure")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "pump-check.txt")
        self.assertEqual(rows[0]["start_word"], 0)
        self.assertIn("inlet pressure", rows[0]["text"])

    def test_no_evidence_keeps_stdout_empty(self):
        for args in [("unmatched",), ("pump pressure", "--max-chars", "0")]:
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn("No evidence", result.stderr)

    def test_negative_budget_reports_usage_error(self):
        result = self.run_demo("pump pressure", "--max-chars", "-1")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("--max-chars must be nonnegative", result.stderr)
