"""Source-aware BM25 retrieval with stable passage citations."""
from collections import Counter
from dataclasses import dataclass
from math import log1p

from retrieval import tokenize


@dataclass(frozen=True)
class Passage:
    source: str
    start_word: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float


class SourceIndex:
    """Index named documents without external dependencies or model calls."""

    def __init__(self, documents, chunk_size=160, overlap=30):
        if chunk_size < 1 or not 0 <= overlap < chunk_size:
            raise ValueError("require chunk_size > overlap >= 0")
        passages = []
        for source, text in documents.items():
            words = text.split()
            for start in range(0, len(words), chunk_size - overlap):
                end = min(start + chunk_size, len(words))
                passages.append(Passage(source, start, " ".join(words[start:end])))
                if end == len(words):
                    break
        self.passages = tuple(passages)
        self._counts = [Counter(tokenize(p.text)) for p in self.passages]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._average = sum(self._lengths) / len(self._lengths) if self._lengths else 0
        self._df = Counter(term for counts in self._counts for term in counts)

    def search(self, query, k=3, *, aliases=None):
        """Return positive BM25 hits, optionally expanding explicit token aliases.

        Aliases map query tokens to iterables of alternative tokens. Expansion
        is one hop only; original terms are retained and duplicates removed.
        """
        if k < 1:
            raise ValueError("k must be positive")
        terms = set(tokenize(query))
        if aliases:
            terms |= {alternative for term in terms
                      for alias in aliases.get(term, ())
                      for alternative in tokenize(alias)}
        if not self._average or not terms:
            return []
        hits = []
        for passage, counts, length in zip(self.passages, self._counts, self._lengths):
            score = 0.0
            for term in sorted(terms):
                tf = counts[term]
                if tf:
                    df = self._df[term]
                    idf = log1p((len(self.passages) - df + 0.5) / (df + 0.5))
                    norm = 1.2 * (0.25 + 0.75 * length / self._average)
                    score += idf * tf * 2.2 / (tf + norm)
            if score:
                hits.append(SearchHit(passage, score))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]
