import json
import unittest

from bedrock_adapter import BedrockClaudeAdapter


class FakeBody:
    def __init__(self, value):
        self.value = value

    def read(self):
        return json.dumps(self.value).encode("utf-8")


class FakeBedrockClient:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def invoke_model(self, **kwargs):
        self.kwargs = kwargs
        return {"body": FakeBody(self.response)}


class BedrockAdapterTests(unittest.TestCase):
    def test_invokes_claude_and_parses_structured_output(self):
        expected = {
            "answer": "Inspect pump pressure before restart.",
            "citations": [{"source": "pump.txt", "start_word": 0}],
        }
        client = FakeBedrockClient({
            "content": [{"type": "text", "text": json.dumps(expected)}]
        })
        adapter = BedrockClaudeAdapter(client)
        actual = adapter.generate(
            "What should the operator inspect?",
            '{"source":"pump.txt","start_word":0,"text":"Inspect pump pressure before restart."}',
        )
        self.assertEqual(actual, expected)
        self.assertEqual(client.kwargs["modelId"], "anthropic.claude-3-5-haiku-20241022-v1:0")
        request = json.loads(client.kwargs["body"])
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(request["messages"][0]["role"], "user")

    def test_rejects_unexpected_response_shape(self):
        client = FakeBedrockClient({"content": []})
        with self.assertRaises(ValueError):
            BedrockClaudeAdapter(client).generate("question", "{}")


if __name__ == "__main__":
    unittest.main()
