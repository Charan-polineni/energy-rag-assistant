import unittest
from evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_rank_and_miss(self):
        docs = ["pump pump", "pump pressure"]
        cases = [("pump", ["pump pressure"]), ("weather", ["pump pressure"])]
        self.assertEqual(evaluate(cases, docs), {"queries": 2, "hit_rate": 0.5, "mrr": 0.25})

    def test_cutoff(self):
        self.assertEqual(evaluate([("pump", ["pump pressure"])],
                                  ["pump pump", "pump pressure"], k=1)["hit_rate"], 0)

    def test_invalid_cases(self):
        for cases in ([], [("pump", [])]):
            with self.assertRaises(ValueError):
                evaluate(cases, [])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            evaluate([("pump", ["pump"])], ["pump"], k=0)


if __name__ == "__main__":
    unittest.main()
