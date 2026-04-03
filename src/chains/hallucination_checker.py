from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from src.config import LLMFactory

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a grader checking whether an LLM-generated answer is grounded in the provided facts. "
        "Return JSON with key 'score': 'yes' if the answer is fully grounded in the facts, "
        "'no' if it contains hallucinations or unsupported claims."
    )),
    ("human", "Facts:\n{documents}\n\nGenerated answer:\n{generation}"),
])


def get_hallucination_checker(provider: str = None, model: str = None):
    llm = LLMFactory.get_llm(provider=provider, model=model, temperature=0)
    return _PROMPT | llm | JsonOutputParser()
