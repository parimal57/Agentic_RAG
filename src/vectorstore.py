import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
CHROMA_PERSIST = os.getenv("CHROMA_PERSIST", "true").lower() == "true"


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def get_vectorstore(persist: bool = None) -> Chroma:
    should_persist = persist if persist is not None else CHROMA_PERSIST
    embeddings = get_embeddings()
    if should_persist:
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    return Chroma(embedding_function=embeddings)


def add_documents(documents: list, persist: bool = None) -> Chroma:
    should_persist = persist if persist is not None else CHROMA_PERSIST
    embeddings = get_embeddings()
    kwargs = {"documents": documents, "embedding": embeddings}
    if should_persist:
        kwargs["persist_directory"] = PERSIST_DIR
    return Chroma.from_documents(**kwargs)


def get_retriever(vectorstore: Chroma, k: int = 4):
    return vectorstore.as_retriever(search_kwargs={"k": k})
