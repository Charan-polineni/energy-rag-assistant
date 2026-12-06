"""Offline evidence retrieval baseline for a future RAG generation layer.

Run python evidence_retrieval_demo.py --test for self-contained checks.
No cloud credentials, external dependencies or real operational data required.
"""
import argparse
import json
import re
import unittest
from dataclasses import dataclass

@dataclass(frozen=True)
class Document:
    source_id: str
    text: str

def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "a", "an", "the", "is", "what", "how", "to", "for", "of", "and", "in"
    }

def retrieve(query, documents, min_overlap=0.5, top_k=3):
    """Rank by query-token coverage; abstain if no evidence meets threshold."""
    if not 0 < min_overlap <= 1 or top_k < 1:
        raise ValueError("Invalid retrieval configuration")
    terms = tokens(query)
    if not terms:
        return {"status": "insufficient_evidence", "evidence": []}
    ranked = []
    for doc in documents:
        score = len(terms & tokens(doc.text)) / len(terms)
        if score >= min_overlap:
            ranked.append({"source_id": doc.source_id, "excerpt": doc.text,
                           "score": score})
    ranked.sort(key=lambda item: (-item["score"], item["source_id"]))
    return {"status": "evidence_found" if ranked else "insufficient_evidence",
            "evidence": ranked[:top_k]}

# Fictional examples only; not operational or safety guidance.
DOCUMENTS = [
    Document("demo-001", "Solar generation forecasts use irradiance estimates."),
    Document("demo-002", "Wind generation forecasts use wind speed estimates."),
]

class RetrievalTests(unittest.TestCase):
    def test_relevant_source(self):
        result = retrieve("solar irradiance", DOCUMENTS)
        self.assertEqual(result["status"], "evidence_found")
        self.assertEqual(result["evidence"][0]["source_id"], "demo-001")

    def test_unrelated_query(self):
        self.assertEqual(retrieve("payroll vacation", DOCUMENTS),
                         {"status": "insufficient_evidence", "evidence": []})

    def test_empty_query(self):
        self.assertEqual(retrieve("the", DOCUMENTS)["evidence"], [])

    def test_top_k_and_tie_break(self):
        self.assertEqual(retrieve("generation", DOCUMENTS, top_k=1)
                         ["evidence"][0]["source_id"], "demo-001")

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            retrieve("solar", DOCUMENTS, min_overlap=0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="solar irradiance")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=["evidence_retrieval_demo"], verbosity=2)
    else:
        print(json.dumps(retrieve(args.query, DOCUMENTS), indent=2))
