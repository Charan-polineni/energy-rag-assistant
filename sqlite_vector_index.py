"""Persistent SQLite vector retrieval with source-aware citations."""
from contextlib import closing
import json
import math
import os
import sqlite3
from pathlib import Path

from source_index import Passage, SearchHit, SourceIndex


class SQLiteVectorIndex:
    """Store and rank normalized embeddings while preserving source offsets."""

    provider = "sqlite-vector"

    def __init__(self, database_path, embedder):
        self.database_path = str(database_path)
        self.embedder = embedder
        self.model_id = getattr(embedder, "model_id", "custom")
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS passages (
                    source TEXT NOT NULL,
                    start_word INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    PRIMARY KEY (source, start_word, model_id)
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_passages_model ON passages(model_id)"
            )

    def index_documents(self, documents, chunk_size=160, overlap=30):
        if chunk_size < 1 or not 0 <= overlap < chunk_size:
            raise ValueError("require chunk_size > overlap >= 0")
        rows = []
        for source, text in documents.items():
            words = text.split()
            for start in range(0, len(words), chunk_size - overlap):
                end = min(start + chunk_size, len(words))
                passage = " ".join(words[start:end])
                vector = self.embedder.embed(passage)
                rows.append((source, start, passage, self.model_id,
                             json.dumps(vector, separators=(",", ":"))))
                if end == len(words):
                    break
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute("DELETE FROM passages WHERE model_id = ?", (self.model_id,))
            connection.executemany(
                "INSERT INTO passages(source,start_word,text,model_id,embedding) "
                "VALUES(?,?,?,?,?)", rows
            )
        return len(rows)

    @staticmethod
    def _cosine(left, right):
        if len(left) != len(right) or not left:
            return 0.0
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

    def search(self, query, k=3, *, aliases=None):
        if k < 1:
            raise ValueError("k must be positive")
        if not isinstance(query, str) or not query.strip():
            return []
        # Explicit lexical aliases are not applied to semantic vector search.
        del aliases
        query_vector = self.embedder.embed(query)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            rows = connection.execute(
                "SELECT source,start_word,text,embedding FROM passages WHERE model_id = ?",
                (self.model_id,),
            ).fetchall()
        hits = []
        for source, start_word, text, raw_vector in rows:
            score = self._cosine(query_vector, json.loads(raw_vector))
            hits.append(SearchHit(Passage(source, start_word, text), score))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]


def create_retriever_from_env(documents):
    """Build lexical default or a pre-indexed Bedrock/Titan SQLite vector index."""
    import os

    provider = os.getenv("ENERGY_RAG_RETRIEVAL_PROVIDER", "bm25").strip().lower()
    if provider == "bm25":
        return SourceIndex(documents)
    if provider != "bedrock":
        raise ValueError("ENERGY_RAG_RETRIEVAL_PROVIDER must be 'bm25' or 'bedrock'")
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    if not region:
        raise RuntimeError("Set AWS_REGION or AWS_DEFAULT_REGION for Bedrock retrieval")
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError(
            "Bedrock retrieval requires boto3; install requirements-bedrock.txt"
        ) from exc
    from bedrock_embeddings import BedrockTitanEmbedder

    model_id = os.getenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    database_path = os.getenv("ENERGY_RAG_VECTOR_DB", "data/energy_vectors.sqlite3")
    if not Path(database_path).is_file():
        raise RuntimeError(
            "Vector index not found; run 'python build_vector_index.py' first"
        )
    client = boto3.client("bedrock-runtime", region_name=region)
    embedder = BedrockTitanEmbedder(client, model_id=model_id)
    return SQLiteVectorIndex(database_path, embedder)
