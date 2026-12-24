import json
import unittest

from bedrock_embeddings import BedrockTitanEmbedder


class Body:
    def read(self):
        return json.dumps({"embedding": [0.1, 0.2, 0.3]}).encode("utf-8")


class FakeClient:
    def __init__(self):
        self.request = None

    def invoke_model(self, **kwargs):
        self.request = kwargs
        return {"body": Body()}


class BedrockEmbeddingTests(unittest.TestCase):
    def test_titan_embedding_request_and_response(self):
        client = FakeClient()
        embedder = BedrockTitanEmbedder(client, dimensions=256)
        # Use a fake 256-dimensional payload without making an AWS call.
        class FullBody:
            def read(self):
                return json.dumps({"embedding": [0.25] * 256}).encode("utf-8")
        client.invoke_model = lambda **kwargs: (setattr(client, "request", kwargs) or {"body": FullBody()})
        vector = embedder.embed("pump pressure")
        self.assertEqual(len(vector), 256)
        self.assertEqual(client.request["modelId"], "amazon.titan-embed-text-v2:0")
        self.assertEqual(json.loads(client.request["body"])["normalize"], True)

    def test_rejects_invalid_input_and_dimensions(self):
        with self.assertRaises(ValueError):
            BedrockTitanEmbedder(FakeClient(), dimensions=128)
        with self.assertRaises(ValueError):
            BedrockTitanEmbedder(FakeClient()).embed(" ")


if __name__ == "__main__":
    unittest.main()
