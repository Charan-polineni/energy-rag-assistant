"""Small, dependency-free lexical retrieval baseline for RAG experiments."""
import re
from collections import Counter

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def retrieve(query, documents, k=3):
    """Return (document, score) pairs; omit documents with no overlap."""
    if k < 1:
        raise ValueError("k must be positive")
    terms = set(tokenize(query))
    ranked = []
    for document in documents:
        counts = Counter(tokenize(document))
        score = sum(counts[t] for t in terms)
        if score:
            ranked.append((document, score))
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)[:k]
