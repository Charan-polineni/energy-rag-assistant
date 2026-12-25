import tempfile
import unittest
from pathlib import Path

from sqlite_vector_index import SQLiteVectorIndex


class FakeEmbedder:
    model_id = "fake-v1"

    def embed(self, text):
        lowered = text.lower()
        if "pump" in lowered or "pressure" in lowered:
            return [1.0, 0.0]
        return [0.0, 1.0]


class VectorIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temp_dir.name) / "vectors.sqlite3")
        self.index = SQLiteVectorIndex(self.database, FakeEmbedder())

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_indexes_and_ranks_source_aware_passages(self):
        count = self.index.index_documents({
            "pump.txt": "Inspect pump pressure before restart.",
            "weather.txt": "Review the wind forecast.",
        }, chunk_size=20, overlap=0)
        self.assertEqual(count, 2)
        hits = self.index.search("pump pressure")
        self.assertEqual(hits[0].passage.source, "pump.txt")
        self.assertEqual(hits[0].passage.start_word, 0)
        self.assertGreater(hits[0].score, hits[1].score)

    def test_reindex_replaces_rows_for_same_model(self):
        self.index.index_documents({"pump.txt": "Inspect pump pressure."}, chunk_size=20, overlap=0)
        self.index.index_documents({"weather.txt": "Review wind forecast."}, chunk_size=20, overlap=0)
        hits = self.index.search("wind")
        self.assertEqual([hit.passage.source for hit in hits], ["weather.txt"])

    def test_database_can_be_removed_after_operations(self):
        self.index.index_documents({"pump.txt": "Inspect pump pressure."}, chunk_size=20, overlap=0)
        self.index.search("pump pressure")
        Path(self.database).unlink()
        self.assertFalse(Path(self.database).exists())

    def test_empty_query_and_invalid_k(self):
        self.index.index_documents({"pump.txt": "Inspect pump pressure."}, chunk_size=20, overlap=0)
        self.assertEqual(self.index.search(" "), [])
        with self.assertRaises(ValueError):
            self.index.search("pump", k=0)


if __name__ == "__main__":
    unittest.main()
