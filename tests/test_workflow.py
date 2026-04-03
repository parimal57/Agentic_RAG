import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from graph.edges import route_after_grading, route_after_hallucination_check
from graph.state import GraphState


def _state(**kwargs) -> GraphState:
    defaults: GraphState = {
        "question": "What is SFDR?",
        "generation": None,
        "documents": [],
        "web_search_needed": False,
        "retries": 0,
        "node_trace": [],
    }
    defaults.update(kwargs)
    return defaults


# ── route_after_grading ───────────────────────────────────────────────────────

def test_generates_when_docs_relevant():
    assert route_after_grading(_state(web_search_needed=False)) == "generate"


def test_rewrites_when_no_relevant_docs_first_attempt():
    assert route_after_grading(_state(web_search_needed=True, retries=0)) == "rewrite_query"


def test_rewrites_when_no_relevant_docs_second_attempt():
    assert route_after_grading(_state(web_search_needed=True, retries=1)) == "rewrite_query"


def test_falls_back_to_web_search_after_max_retries():
    assert route_after_grading(_state(web_search_needed=True, retries=2)) == "web_search"


# ── route_after_hallucination_check ──────────────────────────────────────────

def test_ends_when_answer_is_grounded():
    state = _state(node_trace=["hallucination_check:yes"])
    assert route_after_hallucination_check(state) == "end"


def test_retries_when_answer_is_hallucinated():
    state = _state(node_trace=["hallucination_check:no"], retries=0)
    assert route_after_hallucination_check(state) == "generate"


def test_ends_after_max_retries_even_if_hallucinated():
    state = _state(node_trace=["hallucination_check:no"], retries=2)
    assert route_after_hallucination_check(state) == "end"
