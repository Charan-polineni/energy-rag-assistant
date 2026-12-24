"""Build the local SQLite vector index using Amazon Titan embeddings."""
import os

from bedrock_embeddings import BedrockTitanEmbedder
from demo import load_documents
from sqlite_vector_index import SQLiteVectorIndex


def main():
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: python -m pip install -r requirements-bedrock.txt") from exc
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    if not region:
        raise SystemExit("Set AWS_REGION or AWS_DEFAULT_REGION before indexing.")
    model_id = os.getenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    database_path = os.getenv("ENERGY_RAG_VECTOR_DB", "data/energy_vectors.sqlite3")
    client = boto3.client("bedrock-runtime", region_name=region)
    index = SQLiteVectorIndex(database_path, BedrockTitanEmbedder(client, model_id=model_id))
    count = index.index_documents(load_documents())
    print(f"Indexed {count} passages into {database_path} using {model_id}.")


if __name__ == "__main__":
    main()
