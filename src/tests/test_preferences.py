from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from src.agents.graph import create_agent

from src.agents.nodes import preference_elicitation_node


def test_node_switches_genre_and_keeps_decade():
    model = FakeListChatModel(responses=[
        '{"genres": {"Comedy": "clear", "Thriller": "prefer"}, "question": null}'
    ])
    state = {
        "user_preferences": {
            "genres": ["Comedy"],
            "key_attributes": {"decade": "1990s"},
        },
        "messages": [HumanMessage(content="Actually, a thriller instead.")],
    }

    result = preference_elicitation_node(state, model=model)

    assert result["user_preferences"]["genres"] == ["Thriller"]
    assert result["user_preferences"]["key_attributes"] == {"decade": "1990s"}
    assert result["ready_to_recommend"] is True


def test_vague_request_asks_a_clarifying_question():
    question = "Would you prefer a comedy or a thriller?"
    model = FakeListChatModel(responses=[
        '{"question": "Would you prefer a comedy or a thriller?"}'
    ])
    state = {"messages": [HumanMessage(content="Help me pick a movie.")]}

    result = preference_elicitation_node(state, model=model)

    assert result["ready_to_recommend"] is False
    assert result["messages"][-1].content == question
    assert result["user_preferences"]["genres"] == []


def test_same_session_remembers_the_decade():
    model = FakeListChatModel(responses=[
        '{"attributes": {"decade": "1990s"}, "question": "Which genre?"}',
        '{"genres": {"Comedy": "prefer"}, "question": null}',
    ])
    agent = create_agent(model=model)
    session = {"configurable": {"thread_id": "movie-night"}}

    first = agent.invoke(
        {"messages": [HumanMessage(content="Something from the 1990s.")]},
        config=session,
    )
    assert first["messages"][-1].content == "Which genre?"

    second = agent.invoke(
        {"messages": [HumanMessage(content="Comedy, please.")]},
        config=session,
    )
    assert second["user_preferences"]["genres"] == ["Comedy"]
    assert second["user_preferences"]["key_attributes"]["decade"] == "1990s"
    assert second["ready_to_recommend"] is True