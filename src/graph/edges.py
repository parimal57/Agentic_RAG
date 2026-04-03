from src.graph.state import GraphState

MAX_RETRIES = 2


def route_after_grading(state: GraphState) -> str:
    if state.get("web_search_needed"):
        if state.get("retries", 0) < MAX_RETRIES:
            return "rewrite_query"
        return "web_search"
    return "generate"


def route_after_hallucination_check(state: GraphState) -> str:
    trace = state.get("node_trace", [])
    last = trace[-1] if trace else ""
    if "hallucination_check:yes" in last:
        return "end"
    if state.get("retries", 0) < MAX_RETRIES:
        return "generate"
    return "end"
