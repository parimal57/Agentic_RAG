from langgraph.graph import StateGraph, END
from src.graph.state import GraphState
from src.graph.nodes import make_nodes
from src.graph.edges import route_after_grading, route_after_hallucination_check


def build_workflow(retriever, provider: str = None, model: str = None):
    nodes = make_nodes(retriever, provider=provider, model=model)

    workflow = StateGraph(GraphState)
    for name, fn in nodes.items():
        workflow.add_node(name, fn)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
            "generate": "generate",
        },
    )

    workflow.add_edge("rewrite_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "check_hallucination")

    workflow.add_conditional_edges(
        "check_hallucination",
        route_after_hallucination_check,
        {
            "generate": "generate",
            "end": END,
        },
    )

    return workflow.compile()
