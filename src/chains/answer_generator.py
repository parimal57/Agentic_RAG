from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLMFactory

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an assistant for question-answering tasks. "
        "Use the following retrieved context to answer the question. "
        "If you don't know the answer, say so. Keep the answer concise and accurate.\n\n"
        "Context:\n{context}"
    )),
    ("human", "{question}"),
])


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def get_answer_generator(provider: str = None, model: str = None):
    llm = LLMFactory.get_llm(provider=provider, model=model, temperature=0)
    return _PROMPT | llm | StrOutputParser()
