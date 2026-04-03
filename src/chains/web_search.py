import os
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document

load_dotenv()


def web_search(query: str, max_results: int = 3) -> list[Document]:
    tool = TavilySearchResults(
        max_results=max_results,
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
    )
    results = tool.invoke(query)
    return [
        Document(
            page_content=r["content"],
            metadata={"source": r["url"], "type": "web_search"},
        )
        for r in results
    ]
