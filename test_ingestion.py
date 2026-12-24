import tempfile
import unittest
from pathlib import Path

from ingestion import load_text_documents


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_loads_nested_text_files_with_stable_relative_ids(self):
        (self.root / "b.txt").write_text("  wind log  ", encoding="utf-8")
        nested = self.root / "manuals"
        nested.mkdir()
        (nested / "pump.TXT").write_text("pump pressure", encoding="utf-8")
        (self.root / "ignore.md").write_text("not ingested", encoding="utf-8")
        self.assertEqual(load_text_documents(self.root), {
            "b.txt": "wind log",
            "manuals/pump.TXT": "pump pressure",
        })

    def test_rejects_missing_directory_and_empty_corpus(self):
        with self.assertRaises(FileNotFoundError):
            load_text_documents(self.root / "missing")
        (self.root / "empty.txt").write_text("  ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no non-empty"):
            load_text_documents(self.root)

    def test_enforces_file_and_total_byte_limits(self):
        (self.root / "large.txt").write_text("12345", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "per-file"):
            load_text_documents(self.root, max_file_bytes=4)
        with self.assertRaisesRegex(ValueError, "total byte"):
            load_text_documents(self.root, max_total_bytes=4)

    def test_enforces_file_count_limit(self):
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        (self.root / "b.txt").write_text("b", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "file-count"):
            load_text_documents(self.root, max_files=1)

    def test_empty_text_files_still_count_toward_file_limit(self):
        (self.root / "a.txt").write_text("", encoding="utf-8")
        (self.root / "b.txt").write_text("useful", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "file-count"):
            load_text_documents(self.root, max_files=1)

    def test_rejects_invalid_utf8(self):
        (self.root / "invalid.txt").write_bytes(bytes([255]))
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_text_documents(self.root)


if __name__ == "__main__":
    unittest.main()
