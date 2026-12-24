"""A localhost-only HTTP demo for cited energy evidence and optional Bedrock generation."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from answer import answer_question
from demo import DOMAIN_ALIASES, load_documents
from grounded_generation import generate_grounded_answer
from bedrock_adapter import create_adapter_from_env
from sqlite_vector_index import create_retriever_from_env

MAX_REQUEST_BYTES = 8192
DOCUMENTS = load_documents()
INDEX = create_retriever_from_env(DOCUMENTS)
MODEL_ADAPTER = create_adapter_from_env()


def reject_duplicate_keys(pairs):
    """Reject ambiguous JSON objects rather than silently overwriting fields."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, format, *args):
        # Do not record user queries, headers, or paths.
        pass

    def reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ok", "generation_provider": getattr(MODEL_ADAPTER, "provider", "mock"), "retrieval_provider": getattr(INDEX, "provider", "bm25")})
        else:
            self.reply(404, {"error": "not_found"})

    def do_POST(self):
        if self.path not in ("/v1/answer", "/v1/grounded-answer"):
            self.reply(404, {"error": "not_found"})
            return
        grounded_mode = self.path == "/v1/grounded-answer"
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "expected_application_json"})
            return
        if self.headers.get_all("Transfer-Encoding"):
            self.reply(400, {"error": "unsupported_transfer_encoding"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            self.reply(400, {"error": "invalid_content_length"})
            return
        try:
            length = int(lengths[0])
        except ValueError:
            self.reply(400, {"error": "invalid_content_length"})
            return
        if not 0 < length <= MAX_REQUEST_BYTES:
            self.reply(413 if length > MAX_REQUEST_BYTES else 400,
                       {"error": "invalid_request_size"})
            return
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete body")
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
        except (ValueError, TimeoutError, RecursionError):
            self.reply(400, {"error": "invalid_json"})
            return
        if not isinstance(data, dict) or set(data) - {"query", "expand", "k", "max_chars"}:
            self.reply(400, {"error": "invalid_fields"})
            return
        query = data.get("query")
        expand = data.get("expand", False)
        k = data.get("k", 3)
        max_chars = data.get("max_chars", 4000)
        if (not isinstance(query, str) or not query.strip() or len(query) > 1000
                or type(expand) is not bool
                or type(k) is not int or not 1 <= k <= 5
                or type(max_chars) is not int or not 0 <= max_chars <= 4000):
            self.reply(400, {"error": "invalid_parameters"})
            return
        aliases = DOMAIN_ALIASES if expand else None
        if grounded_mode:
            result = generate_grounded_answer(
                INDEX, query, MODEL_ADAPTER, k=k, max_chars=max_chars,
                aliases=aliases,
            )
            payload = {
                "status": result.status,
                "reason": result.reason,
                "answer": result.answer,
                "citations": list(result.citations),
            }
        else:
            payload = answer_question(INDEX, query, k=k, max_chars=max_chars,
                                      aliases=aliases)
        self.reply(200, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Local demo listening on http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
