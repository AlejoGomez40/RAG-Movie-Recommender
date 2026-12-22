"""
Tests for the UI's mock agent: clarifying questions, grounded recommendations,
and session state kept per thread_id by the MemorySaver.
"""

import csv

from langchain_core.messages import HumanMessage

from src.ui.mock_agent import MOCK_CATALOG, build_mock_agent
from src.utils import config


def _ask(agent, thread_id, text):
    result = agent.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result, result["messages"][-1]


def test_vague_request_gets_question_with_options():
    agent = build_mock_agent()
    _, reply = _ask(agent, "s1", "Help me pick a movie.")
    assert "recommendations" not in reply.additional_kwargs
    assert reply.additional_kwargs["options"]


def test_recommendations_have_details_and_explanations():
    agent = build_mock_agent()
    _, reply = _ask(agent, "s1", "Something funny please")
    items = reply.additional_kwargs["recommendations"]
    assert items
    for item in items:
        assert item["movie_id"] and item["title"] and item["explanation"]
        assert "Comedy" in item["genres"]


def test_same_thread_remembers_preferences_other_thread_does_not():
    agent = build_mock_agent()
    _ask(agent, "alice", "I like sci-fi")
    result, reply = _ask(agent, "alice", "but no thriller, from the 80s")
    assert result["user_preferences"]["genres"] == ["Sci-Fi"]
    assert result["user_preferences"]["excluded_genres"] == ["Thriller"]
    assert result["user_preferences"]["key_attributes"]["decade"] == "1980s"
    assert [i["title"] for i in reply.additional_kwargs["recommendations"]] == ["Back to the Future"]

    other, _ = _ask(agent, "bob", "hello")
    assert other["user_preferences"]["genres"] == []


def test_mock_catalog_entries_exist_in_movielens():
    movies_csv = config.RAW_DATA_PATH / "movies.csv"
    if not movies_csv.exists():
        return  # dataset is gitignored; skip when it is not downloaded
    with open(movies_csv, encoding="utf-8", newline="") as f:
        rows = {row["movieId"]: row for row in csv.DictReader(f)}
    for movie in MOCK_CATALOG:
        assert rows[movie["movie_id"]]["title"] == movie["title"]
        assert rows[movie["movie_id"]]["genres"] == movie["genres"]
