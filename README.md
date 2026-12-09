# Energy RAG Assistant

A small Python prototype for retrieving relevant passages from energy operations documents. The current implementation is a lexical baseline, not a deployed LLM or vector-search service.

## Quick start

Python 3.9+; the retrieval module and its tests use only the standard library.

```bash
python -m unittest -v test_retrieval
```

```python
from retrieval import retrieve

passages = ["Inspect pump pressure", "Review weather forecast", "Pump maintenance"]
print(retrieve("pump pressure", passages, k=2))
```

Expected result: `[("Inspect pump pressure", 2), ("Pump maintenance", 1)]`.

## Retrieval behavior

The ranker lowercases text, extracts ASCII alphanumeric tokens, and scores passages by the frequency of distinct query terms. Zero-overlap passages are excluded; ties preserve input order. An empty query returns no results. The result limit must be positive.

## Limitations and next steps

- Lexical matching misses synonyms and can favor repetitive passages.
- Scores are not calibrated confidence estimates.
- No generation, cloud integration, authentication or production deployment is implemented by this baseline.
- Future work: document identifiers and citations, evaluation datasets, hybrid retrieval, and grounded answer generation with abstention.

Use synthetic or authorized documents only; do not commit operational secrets or confidential data.
