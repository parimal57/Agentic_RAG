from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, TextLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_documents(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        return WebBaseLoader(source).load()

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {source}")

    ext = path.suffix.lower()
    loader_cls = SUPPORTED_EXTENSIONS.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext!r}. Supported: {list(SUPPORTED_EXTENSIONS.keys())}")

    return loader_cls(str(path)).load()


def load_directory(dir_path: str) -> list:
    documents = []
    for file in Path(dir_path).rglob("*"):
        if file.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                documents.extend(load_documents(str(file)))
            except Exception as e:
                print(f"Warning: could not load {file}: {e}")
    return documents


def chunk_documents(documents: list, chunk_size: int = 1500, chunk_overlap: int = 300) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)
