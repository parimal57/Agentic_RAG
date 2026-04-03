from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import LLMFactory

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a query rewriter. Improve the user's question to make it more suitable for "
        "vector store retrieval — more specific and retrieval-friendly. "
        "Return only the rewritten question, nothing else."
    )),
    ("human", "Original question: {question}\n\nRewritten question:"),
])


def get_query_rewriter(provider: str = None, model: str = None):
    llm = LLMFactory.get_llm(provider=provider, model=model, temperature=0)
    return _PROMPT | llm | StrOutputParser()
