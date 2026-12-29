import unittest

from eia_benchmark import cosine, embed, fuse, load_data


class EiaBenchmarkTests(unittest.TestCase):
    def test_embedding_is_deterministic_and_normalized(self):
        vector = embed("wind turbine electricity")
        self.assertEqual(vector, embed("wind turbine electricity"))
        self.assertAlmostEqual(cosine(vector, vector), 1)
        self.assertEqual(embed(""), {})

    def test_rank_fusion_deduplicates_and_rewards_agreement(self):
        self.assertEqual(fuse([["a", "a", "b"], ["b", "a"]])[0], "a")
        with self.assertRaises(ValueError):
            fuse([], constant=0)

    def test_all_labels_resolve(self):
        documents, cases = load_data()
        self.assertGreaterEqual(len(documents), 24)
        self.assertGreaterEqual(len(cases), 50)
        self.assertTrue(all(source in documents for _, source in cases))
        self.assertEqual(len(cases), len({query for query, _ in cases}))


if __name__ == "__main__":
    unittest.main()
