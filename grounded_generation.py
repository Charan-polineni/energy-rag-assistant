"""Conservative model-adapter contract for grounded RAG generation.

The mock adapter is deterministic and offline. The validator deliberately
accepts only verbatim evidence spans; it is a safety baseline, not a claim
that semantic entailment can be proven by string matching.
"""
from dataclasses import dataclass
from typing import Optional
import json


@dataclass(frozen=True)
class GroundedResult:
    status: str
    answer: Optional[str]
    citations: tuple
    reason: Optional[str] = None


class MockExtractiveAdapter:
    """Offline adapter that returns the first complete evidence passage."""

    def generate(self, question, evidence_jsonl):
        del question  # The fixture demonstrates the contract, not relevance.
        items = [json.loads(line) for line in evidence_jsonl.splitlines() if line]
        if not items:
            return {"answer": None, "citations": []}
        item = items[0]
        return {
            "answer": item["text"],
            "citations": [{"source": item["source"],
                           "start_word": item["start_word"]}],
        }


def generate_grounded_answer(index, question, adapter, *, k=3, max_chars=4000,
                             aliases=None):
    """Generate only when the adapter cites and reproduces supplied evidence.

    On model errors or malformed/unsupported output, return an evidence-only
    fallback. This checks provenance and verbatim support, not entailment.
    """
    from context import build_evidence

    hits = index.search(question, k=k, aliases=aliases)
    bundle = build_evidence(hits, max_chars=max_chars)
    if not bundle.citations:
        return GroundedResult("abstained", None, (), 
                              "no_matching_evidence" if not hits else "evidence_budget_exceeded")

    evidence = {}
    for line in bundle.text.splitlines():
        item = json.loads(line)
        evidence[(item["source"], item["start_word"])] = item["text"]

    try:
        output = adapter.generate(question, bundle.text)
        if not isinstance(output, dict):
            raise ValueError("invalid_model_output")
        answer = output.get("answer")
        citations = output.get("citations")
        if not isinstance(answer, str) or not answer.strip() or not isinstance(citations, list) or not citations:
            raise ValueError("missing_answer_or_citations")
        normalized = []
        for citation in citations:
            if not isinstance(citation, dict):
                raise ValueError("invalid_citation")
            source, start = citation.get("source"), citation.get("start_word")
            if not isinstance(source, str) or type(start) is not int:
                raise ValueError("invalid_citation")
            key = (source, start)
            passage = evidence.get(key)
            if passage is None or answer not in passage:
                raise ValueError("unsupported_answer_or_citation")
            normalized.append({"source": source, "start_word": start})
        return GroundedResult("grounded", answer, tuple(normalized))
    except Exception:
        fallback = next(iter(evidence.items()))
        (source, start), passage = fallback
        return GroundedResult(
            "evidence_fallback", passage,
            ({"source": source, "start_word": start},),
            "model_output_rejected_or_unavailable",
        )
