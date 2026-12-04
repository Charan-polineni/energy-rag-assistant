import unittest

from chunking import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text(" \n\t "), [])

    def test_short_text_normalizes_whitespace(self):
        self.assertEqual(chunk_text("wind\n solar  power", 5, 1),
                         ["wind solar power"])

    def test_overlapping_windows(self):
        self.assertEqual(chunk_text("a b c d e f g", 4, 2),
                         ["a b c d", "c d e f", "e f g"])

    def test_exact_window_does_not_duplicate_tail(self):
        self.assertEqual(chunk_text("a b c d e f", 4, 2),
                         ["a b c d", "c d e f"])

    def test_no_overlap(self):
        self.assertEqual(chunk_text("a b c d e", 2, 0),
                         ["a b", "c d", "e"])

    def test_invalid_sizes(self):
        for size, overlap in [(0, 0), (-1, 0), (2, -1), (2, 2), (2, 3)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_text("text", size, overlap)


if __name__ == "__main__":
    unittest.main()
