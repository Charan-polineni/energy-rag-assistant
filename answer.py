"""Deterministic, evidence-only answer contract for a local RAG prototype."""
import json

from context import build_evidence


def answer_question(index, query, *, k=3, max_chars=4000, aliases=None):
    """Return cited, verbatim evidence or an explicit abstention.

    This does not generate text, judge entailment, or certify that the
    retrieved passages answer the question. A lexical hit is not confidence.
    """
    hits = index.search(query, k=k, aliases=aliases)
    bundle = build_evidence(hits, max_chars)
    if not bundle.citations:
        reason = "evidence_budget_exceeded" if hits else "no_matching_evidence"
        return {"status": "abstained", "reason": reason,
                "answer": None, "citations": []}
    citations = [json.loads(line) for line in bundle.text.splitlines()]
    return {"status": "evidence_found", "reason": None,
            "answer": "\n".join(item["text"] for item in citations),
            "citations": citations}
