"""Offline retrieval evaluation using labeled passage strings."""
from retrieval import retrieve


def evaluate(cases, documents, k=3):
    """Return mean hit rate and reciprocal rank over labeled queries.

    Each case is a (query, iterable of relevant passage strings) pair.
    Empty case collections or empty relevance labels are invalid.
    """
    if k < 1:
        raise ValueError("k must be positive")
    documents = list(documents)
    hits = reciprocal = count = 0
    for query, relevant in cases:
        relevant = set(relevant)
        if not relevant:
            raise ValueError("each query needs a relevant passage")
        count += 1
        for rank, (passage, _) in enumerate(retrieve(query, documents, k), 1):
            if passage in relevant:
                hits += 1
                reciprocal += 1 / rank
                break
    if not count:
        raise ValueError("at least one case is required")
    return {"queries": count, "hit_rate": hits / count, "mrr": reciprocal / count}
