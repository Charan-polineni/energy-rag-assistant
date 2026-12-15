import unittest

from source_index import Passage, SourceIndex


class SourceIndexTests(unittest.TestCase):
    def test_citations_and_overlap(self):
        index = SourceIndex({"manual.txt": "one two three four five six"},
                            chunk_size=4, overlap=2)
        self.assertEqual(index.passages, (
            Passage("manual.txt", 0, "one two three four"),
            Passage("manual.txt", 2, "three four five six"),
        ))
        self.assertEqual(index.search("six")[0].passage.start_word, 2)

    def test_duplicate_text_keeps_distinct_sources(self):
        index = SourceIndex({"a": "pump pressure", "b": "pump pressure"})
        self.assertEqual([h.passage.source for h in index.search("pump")], ["a", "b"])

    def test_rare_term_and_length_normalization(self):
        index = SourceIndex({"long": "pump " * 100,
                             "specific": "pump pressure", "other": "pump status"})
        self.assertEqual(index.search("PUMP pressure!", k=1)[0].passage.source,
                         "specific")

    def test_empty_and_unmatched(self):
        for index in (SourceIndex({}), SourceIndex({"blank": "  "}),
                      SourceIndex({"punctuation": "!!!"})):
            self.assertEqual(index.search("pump"), [])
        index = SourceIndex({"a": "solar"})
        self.assertEqual(index.search(""), [])
        self.assertEqual(index.search("pump"), [])

    def test_invalid_parameters(self):
        for size, overlap in [(0, 0), (2, 2), (2, -1)]:
            with self.assertRaises(ValueError):
                SourceIndex({}, size, overlap)
        with self.assertRaises(ValueError):
            SourceIndex({}).search("solar", k=0)

    def test_repeated_query_word_not_double_counted(self):
        index = SourceIndex({"manual": "wind turbine"})
        self.assertEqual(index.search("wind wind"), index.search("wind"))

    def test_alias_expansion_is_optional_and_preserves_citations(self):
        index = SourceIndex({"solar.txt": "solar output", "wind.txt": "wind speed"})
        self.assertEqual(index.search("photovoltaic"), [])
        hits = index.search("photovoltaic production",
                            aliases={"photovoltaic": ("solar",),
                                     "production": ("output",)})
        self.assertEqual(hits[0].passage, Passage("solar.txt", 0, "solar output"))

    def test_aliases_are_one_hop_and_deduplicated(self):
        index = SourceIndex({"a": "solar", "b": "wind"})
        aliases = {"pv": ("solar", "solar"), "solar": ("wind",)}
        self.assertEqual(index.search("pv", aliases=aliases), index.search("solar"))
        self.assertEqual(index.search("gearbox", aliases=aliases), [])

    def test_chunking_normalizes_whitespace_and_keeps_partial_tail(self):
        index = SourceIndex({"manual": "a  b\nc d e f g"}, chunk_size=4, overlap=2)
        self.assertEqual(index.passages, (
            Passage("manual", 0, "a b c d"),
            Passage("manual", 2, "c d e f"),
            Passage("manual", 4, "e f g"),
        ))

    def test_chunking_without_overlap(self):
        index = SourceIndex({"manual": "a b c d e"}, chunk_size=2, overlap=0)
        self.assertEqual(index.passages, (
            Passage("manual", 0, "a b"),
            Passage("manual", 2, "c d"),
            Passage("manual", 4, "e"),
        ))
