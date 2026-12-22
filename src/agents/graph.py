"""Build the guarded movie recommendation workflow."""

from functools import partial
from typing import Optional
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.nodes import preference_elicitation_node, guardrail_node, recommendation_node
from src.agents.state import AgentState


def create_agent(checkpointer: Optional[BaseCheckpointSaver] = None, *, model, retriever=None):
    """Validate each chat turn, elicit preferences, and retrieve movies when ready."""
    if checkpointer is None:
        checkpointer = MemorySaver()

    builder = StateGraph(AgentState)
    builder.add_node(
        "elicit_preferences",
        partial(preference_elicitation_node, model=model),
    )
    builder.add_node("input_guardrail", guardrail_node)
    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        lambda state: state["input_allowed"],
        {True: "elicit_preferences", False: END},
    )
    if retriever is None:
        builder.add_edge("elicit_preferences", END)
    else:
        builder.add_node("recommend", partial(recommendation_node, retriever=retriever, model=model))
        
        builder.add_conditional_edges(
            "elicit_preferences",
            lambda state: state["ready_to_recommend"],
            {True: "recommend", False: END},
        )
        builder.add_edge("recommend", END)

    return builder.compile(checkpointer=checkpointer)
