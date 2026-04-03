from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from src.config import LLMFactory

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a grader assessing the relevance of a retrieved document to a user question. "
        "If the document contains keywords or semantic meaning related to the question, grade it as relevant. "
        "Return JSON with a single key 'score' set to 'yes' or 'no'."
    )),
    ("human", "Retrieved document:\n{document}\n\nUser question:\n{question}"),
])


def get_retrieval_grader(provider: str = None, model: str = None):
    llm = LLMFactory.get_llm(provider=provider, model=model, temperature=0)
    return _PROMPT | llm | JsonOutputParser()
