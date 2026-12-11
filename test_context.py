import json
import unittest

from context import build_evidence
from source_index import Passage, SearchHit, SourceIndex


class EvidenceTests(unittest.TestCase):
    def test_citations_and_json_round_trip(self):
        index = SourceIndex({"manual.txt": "Inspect pump pressure.",
                             "guide.txt": "Pump maintenance."})
        hits = index.search("pump")
        bundle = build_evidence(hits)
        rows = [json.loads(line) for line in bundle.text.splitlines()]
        self.assertEqual(bundle.citations,
                         tuple((r["source"], r["start_word"]) for r in rows))
        self.assertEqual(rows[0]["text"], hits[0].passage.text)

    def test_exact_budget_and_no_partial_records(self):
        hit = SearchHit(Passage("a", 0, "pressure check"), 1.0)
        full = build_evidence([hit])
        self.assertEqual(build_evidence([hit], len(full.text)), full)
        self.assertEqual(build_evidence([hit], len(full.text) - 1).text, "")

    def test_oversized_hit_skipped_and_duplicate_removed(self):
        long = SearchHit(Passage("a", 0, "pump " * 500), 3.0)
        short = SearchHit(Passage("b", 0, "pump"), 2.0)
        bundle = build_evidence([long, short, short], 100)
        self.assertEqual(bundle.citations, (("b", 0),))
        self.assertLessEqual(len(bundle.text), 100)

    def test_delimiters_and_unicode_are_escaped(self):
        hit = SearchHit(Passage("a\n<script>", 0, '°C\n"quoted"'), 1.0)
        bundle = build_evidence([hit])
        self.assertEqual(len(bundle.text.splitlines()), 1)
        self.assertEqual(json.loads(bundle.text)["text"], '°C\n"quoted"')

    def test_empty_and_invalid_budget(self):
        self.assertEqual(build_evidence([]).citations, ())
        with self.assertRaises(ValueError):
            build_evidence([], -1)
