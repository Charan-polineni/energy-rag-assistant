"""Optional local FastAPI interface. Defaults to offline retrieval and generation."""
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from demo import load_documents
from grounded_generation import MockExtractiveAdapter
from rag_workflow import build_workflow
from source_index import SourceIndex


MAX_REQUEST_BODY_BYTES = 8192


class RequestBodyLimitMiddleware:
    """Bound buffered HTTP request bodies, including requests without Content-Length."""

    def __init__(self, app, max_bytes=MAX_REQUEST_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def reject_oversized():
            payload = b'{"detail":"request body too large"}'
            await send({
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": payload})

        headers = dict(scope.get("headers", []))
        declared_length = headers.get(b"content-length")
        if declared_length is not None:
            try:
                if int(declared_length) > self.max_bytes:
                    await reject_oversized()
                    return
            except ValueError:
                pass  # Let the ASGI server handle malformed Content-Length.

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await reject_oversized()
                return
            body.extend(chunk)

            if not message.get("more_body", False):
                break

        buffered_body = bytes(body)
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": buffered_body,
                    "more_body": False,
                }
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=5)
    max_chars: int = Field(default=4000, ge=0, le=4000)
    expand: bool = False

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value):
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


def create_app(index=None, adapter=None):
    """Allow injected components in tests; never initialize cloud clients by default."""
    if index is None:
        index = SourceIndex(load_documents())
    if adapter is None:
        adapter = MockExtractiveAdapter()
    workflow = build_workflow(index, adapter)
    app = FastAPI(title="Energy RAG local API", version="1.0")
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)

    @app.get("/health")
    def health():
        return {"status": "ok", "retrieval_provider": getattr(index, "provider", "bm25"),
                "generation_provider": getattr(adapter, "provider", "mock")}

    def run(request: AnswerRequest, mode: str):
        state = request.model_dump()
        state["mode"] = mode
        return workflow.invoke(state)["result"]

    @app.post("/v1/answer")
    def evidence(request: AnswerRequest):
        return run(request, "evidence")

    @app.post("/v1/grounded-answer")
    def grounded(request: AnswerRequest):
        return run(request, "grounded")

    return app


app = create_app()
