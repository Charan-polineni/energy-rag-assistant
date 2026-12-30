"""Optional LangGraph routing for the existing evidence and grounded paths."""
from typing import Any, TypedDict

from answer import answer_question
from demo import DOMAIN_ALIASES
from grounded_generation import generate_grounded_answer


class RagState(TypedDict, total=False):
    query: str
    k: int
    max_chars: int
    expand: bool
    mode: str
    result: dict[str, Any]


def build_workflow(index, adapter):
    """Compile once per application. Retrieval and validation stay in core code."""
    from langgraph.graph import END, START, StateGraph

    def evidence(state: RagState):
        result = answer_question(
            index, state["query"], k=state["k"], max_chars=state["max_chars"],
            aliases=DOMAIN_ALIASES if state["expand"] else None,
        )
        return {"result": result}

    def grounded(state: RagState):
        result = generate_grounded_answer(
            index, state["query"], adapter, k=state["k"],
            max_chars=state["max_chars"],
            aliases=DOMAIN_ALIASES if state["expand"] else None,
        )
        return {"result": {
            "status": result.status, "answer": result.answer,
            "citations": list(result.citations), "reason": result.reason,
        }}

    graph = StateGraph(RagState)
    graph.add_node("evidence", evidence)
    graph.add_node("grounded", grounded)
    graph.add_conditional_edges(
        START, lambda state: state["mode"],
        {"evidence": "evidence", "grounded": "grounded"},
    )
    graph.add_edge("evidence", END)
    graph.add_edge("grounded", END)
    return graph.compile()
