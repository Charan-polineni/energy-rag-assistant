""""Integration tests against an ephemeral loopback HTTP server."""
import http.client
from http.server import ThreadingHTTPServer
import json
import threading
import unittest

from api import Handler, INDEX, MAX_REQUEST_BYTES
from answer import answer_question


class AnswerTests(unittest.TestCase):
    def test_citations_preserve_actual_source(self):
        answer = answer_question(INDEX, "pump pressure")
        self.assertEqual(answer["status"], "evidence_found")
        self.assertEqual(answer["citations"][0]["source"], "pump-check.txt")
        self.assertEqual(answer["citations"][0]["start_word"], 0)
        self.assertEqual(answer["answer"], answer["citations"][0]["text"])

    def test_abstains_without_hits_and_with_insufficient_budget(self):
        self.assertEqual(answer_question(INDEX, "unicorn")["reason"],
                         "no_matching_evidence")
        result = answer_question(INDEX, "pump", max_chars=0)
        self.assertEqual(result, {"status": "abstained",
                                  "reason": "evidence_budget_exceeded",
                                  "answer": None, "citations": []})


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method, path, body=None, content_type="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            headers = {"Content-Type": content_type}
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def post(self, payload):
        return self.request("POST", "/v1/answer", json.dumps(payload))

    def test_health_and_unknown_route(self):
        self.assertEqual(self.request("GET", "/health"),
                         (200, {"status": "ok", "generation_provider": "mock", "retrieval_provider": "bm25"}))
        self.assertEqual(self.request("GET", "/unknown")[0], 404)

    def test_success_returns_cited_verbatim_evidence(self):
        status, result = self.post({"query": "solar inverter"})
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "evidence_found")
        self.assertEqual(result["answer"], result["citations"][0]["text"])
        self.assertEqual(result["citations"][0]["source"], "solar-log.txt")

    def test_abstention_and_opt_in_alias_expansion(self):
        self.assertEqual(self.post({"query": "photovoltaic production"})[1]["status"],
                         "abstained")
        self.assertEqual(self.post({"query": "photovoltaic production", "expand": True})
                         [1]["citations"][0]["source"], "solar-log.txt")
        self.assertEqual(self.post({"query": "solar", "max_chars": 0})[1]["reason"],
                         "evidence_budget_exceeded")

    def test_grounded_generation_http_endpoint(self):
        status, result = self.request(
            "POST", "/v1/grounded-answer", json.dumps({"query": "pump pressure"})
        )
        expected = answer_question(INDEX, "pump pressure")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "grounded")
        self.assertEqual(result["answer"], expected["answer"])
        self.assertEqual(result["citations"], [
            {"source": expected["citations"][0]["source"],
             "start_word": expected["citations"][0]["start_word"]}
        ])

    def test_grounded_generation_endpoint_abstains_without_evidence(self):
        status, result = self.request(
            "POST", "/v1/grounded-answer", json.dumps({"query": "unrelated gearbox"})
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["citations"], [])

    def test_validation(self):
        for data in ({}, {"query": " "}, {"query": 2}, {"query": "x", "k": True},
                     {"query": "x", "k": 6}, {"query": "x", "expand": 1},
                     {"query": "x", "max_chars": -1}, {"query": "x" * 1001},
                     {"query": "x", "unexpected": "field"}, []):
            with self.subTest(data=data):
                self.assertEqual(self.post(data)[0], 400)

    def test_malformed_and_oversized_request(self):
        self.assertEqual(self.request("POST", "/v1/answer", "{")[0], 400)
        self.assertEqual(self.request("POST", "/v1/answer", b"x" * (MAX_REQUEST_BYTES + 1))[0], 413)
        self.assertEqual(self.request("POST", "/v1/answer", "x", "text/plain")[0], 415)

    def test_duplicate_json_fields_are_rejected(self):
        for raw in ('{"query":"solar","query":"pump"}',
                    '{"query":"solar","expand":false,"expand":true}'):
            with self.subTest(raw=raw):
                self.assertEqual(self.request("POST", "/v1/answer", raw),
                                 (400, {"error": "invalid_json"}))

    def test_duplicate_content_length_is_rejected(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.putrequest("POST", "/v1/answer")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", "2")
            conn.putheader("Content-Length", "4")
            conn.endheaders(b"{}")
            response = conn.getresponse()
            self.assertEqual(response.status, 400)
            self.assertEqual(json.loads(response.read()), {"error": "invalid_content_length"})
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
