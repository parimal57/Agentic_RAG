import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))


def test_groq():
    from langchain_groq import ChatGroq

    key = os.getenv("GROQ_API_KEY")
    print("Testing Groq (llama-3.1-8b-instant)...", end=" ")
    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=key)
    response = llm.invoke("Say 'ok'")
    print(f"OK - Response: {response.content}")


def test_openai():
    from langchain_openai import ChatOpenAI

    key = os.getenv("OPENAI_API_KEY")
    print("Testing OpenAI (gpt-4o-mini)...", end=" ")
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=key)
    response = llm.invoke("Say 'ok'")
    print(f"OK - Response: {response.content}")


def test_anthropic():
    from langchain_anthropic import ChatAnthropic

    key = os.getenv("ANTHROPIC_API_KEY")
    print("Testing Anthropic (claude-3-haiku-20240307)...", end=" ")
    llm = ChatAnthropic(model="claude-3-haiku-20240307", api_key=key)
    response = llm.invoke("Say 'ok'")
    print(f"OK - Response: {response.content}")


def test_tavily():
    from langchain_community.tools.tavily_search import TavilySearchResults

    key = os.getenv("TAVILY_API_KEY")
    print("Testing Tavily Search...", end=" ")
    tool = TavilySearchResults(max_results=1, tavily_api_key=key)
    results = tool.invoke("test query")
    print(f"OK - {len(results)} result(s) returned")


if __name__ == "__main__":
    tests = [test_groq, test_openai, test_anthropic, test_tavily]
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"FAILED - {e}")
