"""Optional local FastAPI interface. Defaults to offline retrieval and generation."""
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from demo import load_documents
from grounded_generation import MockExtractiveAdapter
from rag_workflow import build_workflow
from source_index import SourceIndex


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
