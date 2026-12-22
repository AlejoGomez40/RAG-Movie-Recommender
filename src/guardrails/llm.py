import os
from functools import cache

from langchain_openai import ChatOpenAI
from src.utils import config


@cache
def get_llm() -> ChatOpenAI:
    """Use the recommender settings unless a guardrail-specific override is set."""
    return ChatOpenAI(
        api_key=os.getenv("LLM_API_KEY") or config.LLMDUCKT_API_KEY,
        base_url=os.getenv("LLM_BASE_URL") or config.LLMDUCKT_BASE_URL,
        model=os.getenv("LLM_MODEL") or config.LLM_MODEL_NAME,
    )
