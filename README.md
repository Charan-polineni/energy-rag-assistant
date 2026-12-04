# energy-rag-assistant

Early-stage foundation for a retrieval-augmented assistant for energy-related documents.

## Text chunking

Prepare extracted document text as overlapping word windows before embedding:

```python
from chunking import chunk_text

chunks = chunk_text("Wind and solar generate renewable electricity.", chunk_size=4, overlap=1)
print(chunks)
```

Chunk sizes count whitespace-separated words rather than model tokens. Overlap preserves context across boundaries; blank documents produce no chunks. PDF extraction, embedding, indexing, and answer generation are not yet implemented.

## Run tests

Python 3.9 or newer is required for the chunking utility. No external packages are required for its tests:

```sh
python -m unittest discover -v
```

The existing requirements file lists dependencies for planned RAG work.
