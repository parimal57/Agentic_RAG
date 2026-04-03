from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class GraphState(TypedDict):
    question: str
    generation: Optional[str]
    documents: List[Document]
    web_search_needed: bool
    retries: int
    node_trace: List[str]
