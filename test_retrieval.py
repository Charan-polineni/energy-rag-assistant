import unittest
from retrieval import retrieve

class RetrievalTests(unittest.TestCase):
    def test_ranking(self):
        self.assertEqual(retrieve("pump pressure", ["pump", "pump pressure", "weather"])[0], ("pump pressure", 2))

    def test_no_match(self):
        self.assertEqual(retrieve("pump", ["weather"]), [])

    def test_case_and_punctuation(self):
        self.assertEqual(retrieve("PUMP!", ["pump"]), [("pump", 1)])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            retrieve("pump", [], 0)

if __name__ == "__main__":
    unittest.main()
