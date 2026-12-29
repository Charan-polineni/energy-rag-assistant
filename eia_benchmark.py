"""Compare BM25, local hashed lexical embeddings and RRF on EIA articles."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from retrieval import tokenize
from source_index import SourceIndex

DATA = Path(__file__).parent / "benchmarks" / "eia"
DIMENSIONS = 2048


def embed(text):
    """Deterministic sparse feature-hashing vector, without a model download.

    These are lexical features, not pretrained semantic embeddings.
    """
    words = tokenize(text)
    features = Counter("w:" + word for word in words)
    for word in words:
        padded = "^" + word + "$"
        features.update("c:" + padded[i:i + 3] for i in range(len(padded) - 2))
    vector = Counter()
    for feature, count in features.items():
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        vector[number % DIMENSIONS] += count if number & (1 << 63) else -count
    norm = math.sqrt(sum(value * value for value in vector.values()))
    return {key: value / norm for key, value in vector.items()} if norm else {}


def cosine(left, right):
    return sum(value * right.get(key, 0) for key, value in left.items())


def fuse(rankings, *, constant=60):
    """Reciprocal rank fusion over unique source IDs."""
    if constant < 1:
        raise ValueError("constant must be positive")
    scores = Counter()
    for ranking in rankings:
        for rank, source in enumerate(dict.fromkeys(ranking), 1):
            scores[source] += 1 / (constant + rank)
    return sorted(scores, key=lambda source: (-scores[source], source))


def unique_sources(hits):
    return list(dict.fromkeys(hit.passage.source for hit in hits))


def load_data(root=DATA):
    sources = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    documents = {}
    for entry in sources:
        name = entry["file"]
        if Path(name).name != name or name in documents:
            raise ValueError("invalid or duplicate source name")
        raw = (root / "documents" / name).read_text(encoding="utf-8")
        documents[name] = raw.split("\n\n", 1)[1]
    questions = json.loads((root / "questions.json").read_text(encoding="utf-8"))
    cases = []
    for source, *queries in questions:
        if source not in documents or not queries or any(not q.strip() for q in queries):
            raise ValueError("invalid question label")
        cases.extend((query, source) for query in queries)
    return documents, cases


def evaluate(root=DATA, k=3):
    if k < 1:
        raise ValueError("k must be positive")
    documents, cases = load_data(root)
    index = SourceIndex(documents)
    vectors = [embed(p.text) for p in index.passages]
    rows = []
    for query, expected in cases:
        lexical = unique_sources(index.search(query, k=max(1, len(index.passages))))
        query_vector = embed(query)
        scored = sorted(
            ((cosine(query_vector, vector), passage.source)
             for passage, vector in zip(index.passages, vectors)),
            key=lambda pair: (-pair[0], pair[1]),
        )
        dense = list(dict.fromkeys(source for score, source in scored if score > 0))
        rankings = {"bm25": lexical, "hashed_embedding": dense,
                    "hybrid_rrf": fuse([lexical[:50], dense[:50]])}
        ranks = {name: (ranking[:k].index(expected) + 1 if expected in ranking[:k] else None)
                 for name, ranking in rankings.items()}
        rows.append({"query": query, "expected": expected, "ranks_at_k": ranks})
    metrics = {}
    for name in ("bm25", "hashed_embedding", "hybrid_rrf"):
        ranks = [row["ranks_at_k"][name] for row in rows]
        metrics[name] = {
            "hit_rate": sum(rank is not None for rank in ranks) / len(ranks),
            "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
            "misses": sum(rank is None for rank in ranks),
        }
    return {"documents": len(documents), "queries": len(rows), "k": k,
            "metrics": metrics, "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    report = evaluate(k=args.k)
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
