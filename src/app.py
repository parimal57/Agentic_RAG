import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from config import SUPPORTED_PROVIDERS, DEFAULT_MODELS
from document_loader import chunk_documents, load_documents
from graph.workflow import build_workflow
from vectorstore import add_documents, get_retriever, get_vectorstore

st.set_page_config(page_title="CRAG Assistant", layout="wide")
st.title("Corrective RAG Assistant")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("LLM Configuration")
    provider = st.selectbox("Provider", SUPPORTED_PROVIDERS, index=0)
    model = st.text_input("Model", value=DEFAULT_MODELS.get(provider, ""))

    st.divider()
    st.header("Vector Store")
    persist_chroma = st.toggle("Persist to disk", value=True)

    st.divider()
    st.header("Add Documents")
    url_input = st.text_input("URL")
    uploaded_files = st.file_uploader(
        "Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.button("Index Documents"):
        sources = []
        if url_input.strip():
            sources.append(url_input.strip())
        for uploaded_file in uploaded_files:
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                sources.append(tmp.name)

        if not sources:
            st.warning("Provide a URL or upload a file first.")
        else:
            with st.spinner("Loading and indexing…"):
                all_docs = []
                for src in sources:
                    try:
                        all_docs.extend(load_documents(src))
                    except Exception as e:
                        st.error(f"Could not load {src}: {e}")

                if all_docs:
                    chunks = chunk_documents(all_docs)
                    vs = add_documents(chunks, persist=persist_chroma)
                    st.session_state["vectorstore"] = vs
                    st.success(f"Indexed {len(chunks)} chunks from {len(all_docs)} documents.")

# ── Chat ──────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("trace"):
            with st.expander("Graph trace"):
                st.write(" → ".join(msg["trace"]))
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.write(f"- {src}")

if prompt := st.chat_input("Ask a question…"):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    if "vectorstore" not in st.session_state:
        st.session_state["vectorstore"] = get_vectorstore(persist=persist_chroma)

    retriever = get_retriever(st.session_state["vectorstore"])
    app = build_workflow(retriever, provider=provider, model=model or None)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = app.invoke({
                "question": prompt,
                "generation": None,
                "documents": [],
                "web_search_needed": False,
                "retries": 0,
                "node_trace": [],
            })

        answer = result.get("generation") or "No answer generated."
        trace = result.get("node_trace", [])
        sources = sorted({
            doc.metadata.get("source", "unknown")
            for doc in result.get("documents", [])
        })

        st.write(answer)
        if trace:
            with st.expander("Graph trace"):
                st.write(" → ".join(trace))
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.write(f"- {src}")

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer,
            "trace": trace,
            "sources": sources,
        })
