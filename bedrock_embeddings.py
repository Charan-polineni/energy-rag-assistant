"""Amazon Titan Text Embeddings V2 adapter."""
import json
import math


class BedrockTitanEmbedder:
    """Create normalized text embeddings through Amazon Bedrock."""

    def __init__(self, client, model_id="amazon.titan-embed-text-v2:0", dimensions=256):
        if dimensions not in (256, 512, 1024):
            raise ValueError("Titan V2 dimensions must be 256, 512, or 1024")
        self.client = client
        self.model_id = model_id
        self.dimensions = dimensions

    def embed(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("embedding input must be a non-empty string")
        request = {
            "inputText": text,
            "dimensions": self.dimensions,
            "normalize": True,
        }
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(request).encode("utf-8"),
        )
        raw = response["body"].read()
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        vector = payload.get("embedding")
        if (not isinstance(vector, list) or len(vector) != self.dimensions
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in vector)):
            raise ValueError("Bedrock returned an invalid embedding vector")
        return [float(value) for value in vector]
