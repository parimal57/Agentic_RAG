import os
from dotenv import load_dotenv

load_dotenv()

SUPPORTED_PROVIDERS = ["groq", "openai", "anthropic"]

DEFAULT_MODELS = {
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-haiku-20240307",
}


class LLMFactory:
    @staticmethod
    def get_llm(provider: str = None, model: str = None, temperature: float = 0):
        provider = provider or os.getenv("LLM_PROVIDER", "groq")
        model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider)

        if provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(model=model, temperature=temperature, api_key=os.getenv("GROQ_API_KEY"))
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model, temperature=temperature, api_key=os.getenv("OPENAI_API_KEY"))
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model, temperature=temperature, api_key=os.getenv("ANTHROPIC_API_KEY"))
        else:
            raise ValueError(f"Unsupported provider: {provider!r}. Choose from {SUPPORTED_PROVIDERS}")
