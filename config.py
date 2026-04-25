"""
config.py
─────────
Central configuration loader for Grid07.
Reads .env once and exposes a single `get_llm()` factory so every module
uses the same model without duplicating setup logic.
"""

import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()


def get_llm(temperature: float = 0.8):
    """
    Returns a configured LangChain chat model based on LLM_PROVIDER env var.
    Defaults to Groq (llama3-70b-8192) — free, low-latency, excellent quality.

    Args:
        temperature: Creativity dial. Higher = more opinionated bot posts.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in .env")
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        console.print(f"[dim]🤖 LLM: Groq / {model}[/dim]")
        return ChatGroq(api_key=api_key, model=model, temperature=temperature)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set in .env")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        console.print(f"[dim]🤖 LLM: OpenAI / {model}[/dim]")
        return ChatOpenAI(api_key=api_key, model=model, temperature=temperature)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{provider}'. Use 'groq' or 'openai'.")


# Routing threshold — read once, used in Phase 1
ROUTING_THRESHOLD = float(os.getenv("ROUTING_THRESHOLD", "0.25"))

# Embedding model name — read once, used in Phase 1
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")