"""
Chooses which agent the UI talks to.

Set UI_AGENT_MODE in .env:
- `mock`
- `real`
"""

import os

from langgraph.checkpoint.memory import MemorySaver

from src.utils import config


def get_agent_mode() -> str:
    return os.getenv("UI_AGENT_MODE", "mock").strip().lower()


def build_agent(mode: str):
    """Returns a compiled LangGraph graph for the given mode."""
    checkpointer = MemorySaver()

    if mode == "real":
        from langchain_openai import ChatOpenAI
        from src.agents.graph import create_agent
        from src.rag.retriever import get_retriever

        model = ChatOpenAI(
            model=config.LLM_MODEL_NAME,
            api_key=config.LLMDUCKT_API_KEY,
            base_url=config.LLMDUCKT_BASE_URL,
        )
        return create_agent(checkpointer=checkpointer, model=model, retriever=get_retriever(k=20))

    from src.ui.mock_agent import build_mock_agent

    return build_mock_agent(checkpointer=checkpointer)
