import unittest

from grounded_generation import MockExtractiveAdapter, generate_grounded_answer
from source_index import SourceIndex


class BrokenAdapter:
    def generate(self, question, evidence):
        raise RuntimeError("simulated provider outage")


class UnsupportedAdapter:
    def generate(self, question, evidence):
        return {"answer": "The plant is safe.", "citations": [
            {"source": "untrusted.txt", "start_word": 0}
        ]}


class GroundedGenerationTests(unittest.TestCase):
    def setUp(self):
        self.index = SourceIndex({
            "pump.txt": "Inspect pump pressure before restart.",
            "weather.txt": "Review the wind forecast.",
        })

    def test_mock_adapter_returns_verbatim_cited_evidence(self):
        result = generate_grounded_answer(
            self.index, "pump pressure", MockExtractiveAdapter()
        )
        self.assertEqual(result.status, "grounded")
        self.assertEqual(result.answer, "Inspect pump pressure before restart.")
        self.assertEqual(result.citations, (
            {"source": "pump.txt", "start_word": 0},
        ))

    def test_provider_failure_returns_evidence_only_fallback(self):
        result = generate_grounded_answer(self.index, "pump pressure", BrokenAdapter())
        self.assertEqual(result.status, "evidence_fallback")
        self.assertEqual(result.answer, "Inspect pump pressure before restart.")
        self.assertEqual(result.reason, "model_output_rejected_or_unavailable")

    def test_unsupported_citation_and_answer_are_rejected(self):
        result = generate_grounded_answer(
            self.index, "pump pressure", UnsupportedAdapter()
        )
        self.assertEqual(result.status, "evidence_fallback")
        self.assertNotIn("safe", result.answer)

    def test_all_citations_must_support_the_answer(self):
        class MixedCitationAdapter:
            def generate(self, question, evidence):
                return {"answer": "Inspect pump pressure",
                        "citations": [
                            {"source": "pump.txt", "start_word": 0},
                            {"source": "weather.txt", "start_word": 0},
                        ]}

        result = generate_grounded_answer(
            self.index, "pump pressure", MixedCitationAdapter()
        )
        self.assertEqual(result.status, "evidence_fallback")
        self.assertEqual(result.answer, "Inspect pump pressure before restart.")
        self.assertEqual(result.reason, "model_output_rejected_or_unavailable")

    def test_boolean_offset_is_not_accepted_as_integer(self):
        class BooleanOffsetAdapter:
            def generate(self, question, evidence):
                return {"answer": "Inspect pump pressure",
                        "citations": [{"source": "pump.txt", "start_word": True}]}

        result = generate_grounded_answer(
            self.index, "pump pressure", BooleanOffsetAdapter()
        )
        self.assertEqual(result.status, "evidence_fallback")
        self.assertEqual(result.reason, "model_output_rejected_or_unavailable")

    def test_no_retrieval_evidence_abstains(self):
        result = generate_grounded_answer(
            self.index, "unrelated gearbox", MockExtractiveAdapter()
        )
        self.assertEqual(result.status, "abstained")
        self.assertIsNone(result.answer)
        self.assertEqual(result.reason, "no_matching_evidence")

    def test_evidence_budget_exhaustion_abstains(self):
        result = generate_grounded_answer(
            self.index, "pump pressure", MockExtractiveAdapter(), max_chars=0
        )
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.reason, "evidence_budget_exceeded")


if __name__ == "__main__":
    unittest.main()
