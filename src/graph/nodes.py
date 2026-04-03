from src.graph.state import GraphState
from src.chains.retrieval_grader import get_retrieval_grader
from src.chains.answer_generator import get_answer_generator, format_docs
from src.chains.hallucination_checker import get_hallucination_checker
from src.chains.query_rewriter import get_query_rewriter
from src.chains.web_search import web_search


def make_nodes(retriever, provider: str = None, model: str = None) -> dict:
    grader = get_retrieval_grader(provider=provider, model=model)
    generator = get_answer_generator(provider=provider, model=model)
    hallucination_checker = get_hallucination_checker(provider=provider, model=model)
    query_rewriter = get_query_rewriter(provider=provider, model=model)

    def _trace(state: GraphState, label: str) -> list:
        return state.get("node_trace", []) + [label]

    def retrieve(state: GraphState) -> dict:
        docs = retriever.invoke(state["question"])
        return {"documents": docs, "node_trace": _trace(state, "retrieve")}

    def grade_documents(state: GraphState) -> dict:
        question = state["question"]
        filtered = []
        for doc in state["documents"]:
            result = grader.invoke({"document": doc.page_content, "question": question})
            if result.get("score") == "yes":
                filtered.append(doc)
        web_search_needed = len(filtered) == 0
        return {
            "documents": filtered,
            "web_search_needed": web_search_needed,
            "node_trace": _trace(state, "grade_documents"),
        }

    def rewrite_query(state: GraphState) -> dict:
        rewritten = query_rewriter.invoke({"question": state["question"]})
        return {
            "question": rewritten,
            "retries": state.get("retries", 0) + 1,
            "node_trace": _trace(state, "rewrite_query"),
        }

    def web_search_node(state: GraphState) -> dict:
        results = web_search(state["question"])
        return {"documents": results, "node_trace": _trace(state, "web_search")}

    def generate(state: GraphState) -> dict:
        answer = generator.invoke({
            "question": state["question"],
            "context": format_docs(state["documents"]),
        })
        return {"generation": answer, "node_trace": _trace(state, "generate")}

    def check_hallucination(state: GraphState) -> dict:
        result = hallucination_checker.invoke({
            "documents": format_docs(state["documents"]),
            "generation": state["generation"],
        })
        score = result.get("score", "no")
        return {"node_trace": _trace(state, f"hallucination_check:{score}")}

    return {
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "web_search": web_search_node,
        "generate": generate,
        "check_hallucination": check_hallucination,
    }
