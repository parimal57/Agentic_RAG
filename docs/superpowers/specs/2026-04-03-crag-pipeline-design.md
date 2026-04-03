# Corrective RAG Pipeline — Design Spec

## Problem

Build a Retrieval-Augmented Generation system that self-corrects: it grades retrieved documents for relevance, falls back to web search when local docs are insufficient, checks generated answers for hallucinations, and retries when grounding fails.

## Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Orchestration | LangGraph (StateGraph) | Declarative graph with conditional routing fits the CRAG pattern |
| LLM provider | Multi-provider via `LLMFactory` (Groq default) | User wants runtime switching between Groq, OpenAI, Anthropic |
| Vector store | Chroma (persist/ephemeral via config) | Lightweight, local, configurable |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free, local, no API key needed |
| Web search fallback | Tavily | Native LangChain integration, built for RAG |
| Document formats | PDF, TXT, MD, URLs | Covers user's "PDFs + web pages + other formats" requirement |
| UI | Streamlit | Chat + doc upload + graph trace visibility |

## Architecture

```
User Query → [retrieve] → [grade_documents] → relevant? 
                                                  ├─ yes → [generate] → [hallucination_check] → grounded? → answer
                                                  └─ no  → [rewrite_query] → [web_search] → [generate] → ...
```

Max 2 retries on both rewrite and hallucination loops.

## Components

### Config (`src/config.py`)
- `LLMFactory.get_llm(provider, model, temperature)` — lazy imports, returns LangChain chat model
- `SUPPORTED_PROVIDERS`: groq, openai, anthropic
- `DEFAULT_MODELS`: per-provider defaults

### Document Ingestion (`src/document_loader.py`, `src/vectorstore.py`)
- `load_documents(source)` — dispatches to PyPDFLoader, TextLoader, UnstructuredMarkdownLoader, or WebBaseLoader
- `load_directory(dir_path)` — recursively loads all supported files
- `chunk_documents(docs, chunk_size=1000, chunk_overlap=200)` — RecursiveCharacterTextSplitter
- `add_documents(docs, persist)` → Chroma vectorstore
- `get_retriever(vectorstore, k=4)` → LangChain retriever

### Chains (`src/chains/`)
All chains are LCEL pipelines: `prompt | llm | parser`. No state, no side effects.

| Chain | Returns |
|-------|---------|
| `retrieval_grader` | `{"score": "yes"/"no"}` |
| `answer_generator` | answer string |
| `hallucination_checker` | `{"score": "yes"/"no"}` |
| `query_rewriter` | rewritten question string |
| `web_search` | `list[Document]` via Tavily |

### Graph (`src/graph/`)
- `GraphState`: TypedDict with question, generation, documents, web_search_needed, retries, node_trace
- `make_nodes(retriever, provider, model)`: factory returning 6 node functions
- `route_after_grading`: generate / rewrite_query / web_search
- `route_after_hallucination_check`: end / generate (retry)
- `build_workflow()`: compiles the StateGraph

### UI (`src/app.py`)
- Sidebar: LLM provider/model selector, persist toggle, document upload (file + URL)
- Chat: message history with expandable graph trace and sources per answer

## File Structure

```
src/
  __init__.py
  config.py
  document_loader.py
  vectorstore.py
  chains/
    __init__.py
    retrieval_grader.py
    answer_generator.py
    hallucination_checker.py
    query_rewriter.py
    web_search.py
  graph/
    __init__.py
    state.py
    nodes.py
    edges.py
    workflow.py
  app.py
data/documents/
tests/test_api_keys.py
tests/test_workflow.py
.env.example
requirements.txt
```
