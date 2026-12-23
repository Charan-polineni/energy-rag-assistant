import json
import unittest

from bedrock_embeddings import BedrockTitanEmbedder


class FakeBody:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.request = None

    def invoke_model(self, **kwargs):
        self.request = kwargs
        return {"body": FakeBody(self.payload)}


class BedrockEmbeddingTests(unittest.TestCase):
    def test_titan_embedding_request_and_response(self):
        client = FakeClient({"embedding": [0.25] * 256})
        embedder = BedrockTitanEmbedder(client, dimensions=256)
        vector = embedder.embed("pump pressure")
        self.assertEqual(len(vector), 256)
        self.assertEqual(client.request["modelId"], "amazon.titan-embed-text-v2:0")
        self.assertTrue(json.loads(client.request["body"])["normalize"])

    def test_rejects_invalid_input_and_dimensions(self):
        with self.assertRaises(ValueError):
            BedrockTitanEmbedder(FakeClient({"embedding": []}), dimensions=128)
        with self.assertRaises(ValueError):
            BedrockTitanEmbedder(FakeClient({"embedding": []})).embed(" ")

    def test_rejects_wrong_embedding_length(self):
        embedder = BedrockTitanEmbedder(FakeClient({"embedding": [0.1, 0.2]}))
        with self.assertRaises(ValueError):
            embedder.embed("pump pressure")


if __name__ == "__main__":
    unittest.main()
