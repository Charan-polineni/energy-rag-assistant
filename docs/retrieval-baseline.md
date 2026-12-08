# Retrieval baseline

The dependency-free lexical retriever is a starting point for evaluating document retrieval before integrating embeddings or a vector store.

Run tests from the repository root:

    python -m unittest test_retrieval

Example:

    from retrieval import retrieve
    retrieve("pump pressure", ["pump inspection", "pump pressure limits"])

Scores count occurrences of unique query terms. Zero-overlap documents are excluded; ties preserve input order. This is not semantic search and does not normalize document length. Use synthetic or approved public documents only.

For future evaluation, label relevant documents per query and compare recall@k and reciprocal rank against a semantic retriever. Do not interpret retrieval scores as calibrated confidence or use them for operational safety decisions.
