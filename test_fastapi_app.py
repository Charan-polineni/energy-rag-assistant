"""Integration tests for the optional API; core tests need no extra packages."""
import importlib.util
import unittest

HAS_API = all(importlib.util.find_spec(name) for name in ("fastapi", "langgraph", "httpx"))


@unittest.skipUnless(HAS_API, "install requirements-api.txt for API tests")
class FastApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from fastapi_app import create_app
        from source_index import SourceIndex

        index = SourceIndex({"pump.txt": "The pump checklist records inlet pressure."})
        cls.client = TestClient(create_app(index=index))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_health_is_offline(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["generation_provider"], "mock")

    def test_evidence_has_source(self):
        response = self.client.post("/v1/answer", json={"query": "pump pressure"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "evidence_found")
        self.assertEqual(response.json()["citations"][0]["source"], "pump.txt")

    def test_grounded_route_uses_mock_and_cites(self):
        response = self.client.post("/v1/grounded-answer", json={"query": "pump pressure"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "grounded")
        self.assertEqual(response.json()["citations"][0]["source"], "pump.txt")

    def test_no_match_abstains_on_both_routes(self):
        for route in ("/v1/answer", "/v1/grounded-answer"):
            with self.subTest(route=route):
                result = self.client.post(route, json={"query": "zebras"}).json()
                self.assertEqual(result["status"], "abstained")
                self.assertIsNone(result["answer"])

    def test_invalid_requests_are_rejected(self):
        for payload in ({"query": " "}, {"query": "x", "k": 0},
                        {"query": "x", "k": True}, {"query": "x", "extra": 1},
                        {"query": "x" * 1001}, {"query": "x", "max_chars": -1}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/v1/answer", json=payload).status_code, 422)

    def test_oversized_request_body_is_rejected(self):
        response = self.client.post(
            "/v1/answer",
            content=b"x" * 8193,
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json(), {"detail": "request body too large"})

    def test_model_failure_returns_evidence_fallback(self):
        from fastapi.testclient import TestClient
        from fastapi_app import create_app
        from source_index import SourceIndex

        class BrokenAdapter:
            def generate(self, question, evidence):
                raise RuntimeError("simulated failure")

        index = SourceIndex({"pump.txt": "Pump pressure is recorded."})
        with TestClient(create_app(index, BrokenAdapter())) as client:
            result = client.post("/v1/grounded-answer", json={"query": "pump pressure"}).json()
        self.assertEqual(result["status"], "evidence_fallback")
        self.assertEqual(result["citations"][0]["source"], "pump.txt")
