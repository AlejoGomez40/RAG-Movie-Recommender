"""
Example LangGraph workflow node stubs.

NOTE: The node functions below (e.g. elicitation, recommendation, guardrails)
are provided purely as illustrative examples. You are encouraged to extend,
rename, split, replace, or add new node functions to match their specific
agentic architecture and workflow design.
"""

import json
import logging
import os
from typing import Any, Dict, Optional


from src.agents.schemas import PreferenceUpdate, RecommendationResponse, UserPreferences
from src.agents.state import AgentState
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser

from src.agents.preferences import apply_genre_change
from src.guardrails.input_guardrails import validate_input
from src.agents.prompts import PREFERENCE_ELICITATION_SYSTEM_PROMPT, RECOMMENDATION_SYSTEM_PROMPT
from src.agents.schemas import PreferenceUpdate, UserPreferences
from src.guardrails.output_guardrails import (
    FALLBACK_SUMMARY,
    OutputGuardRails,
    fallback_explanation,
    generate_verified,
)

import re
from difflib import get_close_matches
from src.utils import config
from datetime import date




def guardrail_node(state: AgentState) -> Dict[str, Any]:
    """Validate the incoming chat turn before it can affect preferences or retrieval."""
    messages = state["messages"]
    current = messages[-1]
    try:
        allowed, reply = validate_input(current.content, history=list(messages[:-1]))
    except Exception as error:
        logging.getLogger(__name__).warning("Input validation failed (%s)", type(error).__name__)
        allowed, reply = False, "I couldn't check that message. Please try again."

    if allowed:
        return {"input_allowed": True}

    return {
        "input_allowed": False,
        "ready_to_recommend": False,
        "retrieved_items": [],
        "messages": [
            # add_messages replaces the original by ID in subsequent turns' history.
            HumanMessage(id=current.id, content="[Message blocked]"),
            AIMessage(content=reply),
        ],
    }


_output_guardrails: Optional[OutputGuardRails] = None


def _get_output_guardrails() -> OutputGuardRails:
    """Created on first use, then reused (Detoxify is loaded only once)."""
    global _output_guardrails
    if _output_guardrails is None:
        from src.guardrails.base import Decision
        from src.guardrails.profanity_guardrail import DetoxifyScorer, ProfanityGuardrail

        # 'threat' is left out on purpose: the bot describes plots ("a hitman kills everyone")
        abuse_guard = ProfanityGuardrail(DetoxifyScorer(labels=("insult", "identity_attack")))
        _output_guardrails = OutputGuardRails(
            is_abusive=lambda text: abuse_guard.check(text).decision is Decision.BLOCK,
            secret_texts=[RECOMMENDATION_SYSTEM_PROMPT, PREFERENCE_ELICITATION_SYSTEM_PROMPT,
                          os.getenv("INPUT_GUARDRAIL_PROMPT", "")],
        )
    return _output_guardrails


def output_guardrail_node(state: AgentState) -> Dict[str, Any]:
    """
    Checks the assistant's last message (formatting + safety) before the user sees it.
    Problems are repaired by replacing the message (same id = LangGraph replaces it).
    """
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        return {}
    last = messages[-1]
    cards = last.additional_kwargs.get("recommendations")

    content, fixed_cards, problems = _get_output_guardrails().check(last.content, cards)
    if not problems:
        return {}

    logging.getLogger(__name__).warning("Output guardrail repaired the answer: %s", problems)
    kwargs = dict(last.additional_kwargs)
    if fixed_cards is not None:
        kwargs["recommendations"] = fixed_cards
    return {"messages": [AIMessage(id=last.id, content=content, additional_kwargs=kwargs)]}


def preference_elicitation_node(state: AgentState, model) -> Dict[str, Any]:


    preferences = UserPreferences.model_validate(state.get("user_preferences", {}))
    parser = PydanticOutputParser(pydantic_object=PreferenceUpdate)

    instructions = "\n\n".join([
        PREFERENCE_ELICITATION_SYSTEM_PROMPT,
        parser.get_format_instructions(),
    ])
    previous_lists = [
        message.additional_kwargs["recommendations"]
        for message in state["messages"]
        if isinstance(message, AIMessage) and message.additional_kwargs.get("recommendations")
    ]
    latest_titles = [card["title"] for card in previous_lists[-1]] if previous_lists else []
    messages = [
        SystemMessage(content=instructions),
        ("user", f"Saved preferences before this turn: {preferences.model_dump_json()}"),
        ("user", f"Most recent recommendation titles in display order: {json.dumps(latest_titles)}"),
        *state["messages"],
    ]
    update = (model | parser).invoke(messages)

    # Older conversations can use the retriever's name for the upper bound.
    for attributes in (preferences.key_attributes, update.attributes):
        if "max_year" in attributes:
            attributes.setdefault("max_release_year", attributes.pop("max_year"))

    topics = update.attributes.get("required_topics")
    if topics:
        path = config.DATA_DIR / "tag_dictionary.json"
        tags = json.loads(path.read_text(encoding="utf-8"))

        matched = []
        for topic in topics.split(","):
            topic = topic.strip().casefold()
            if topic not in tags:
                matches = get_close_matches(topic, tags, n=1, cutoff=0.8)
                if not matches:
                    return {
                        "ready_to_recommend": False,
                        "messages": [AIMessage(content=(
                            f'I couldn’t find a movie tag close to “{topic}”. '
                            "Could you describe it another way?"
                        ))],
                    }
                topic = matches[0]

            if topic not in matched:
                matched.append(topic)

        update.attributes["required_topics"] = ", ".join(matched)

    for genre, action in update.genres.items():
        preferences = apply_genre_change(preferences, genre, action)

    for saved, changes in (
        (preferences.key_attributes, update.attributes),
        (preferences.feedback, update.feedback),
    ):
        for key, value in changes.items():
            if value is None:
                saved.pop(key, None)
            else:
                saved[key] = value

    result = {
        "user_preferences": preferences.model_dump(),
        "ready_to_recommend": update.question is None,
    }
    if update.request_alternatives:
        skipped = set(state.get("skipped_movie_ids", []))
        for cards in previous_lists:
            skipped.update(str(card["movie_id"]) for card in cards if card.get("movie_id"))
        result["skipped_movie_ids"] = sorted(skipped)
    if update.question:
        result["messages"] = [AIMessage(content=update.question, additional_kwargs={"options": update.options})]
    return result

def recommendation_node(state: AgentState, *, retriever, model) -> Dict[str, Any]:
    """
    Example node stub: Retrieves grounded catalog items via RAG and formats recommendations with explanations.

    NOTE: This is an example node. You can rename, remove, split, or adapt this function.
    TODO: Implement catalog retrieval and recommendation generation logic.
    """

    preferences = UserPreferences.model_validate(state.get("user_preferences", {}))


    attrs = preferences.key_attributes
    required_topics = {
        topic.strip().casefold()
        for topic in (attrs.get("required_topics") or "").split(",")
        if topic.strip()
    }

    structured_keys = {
        "min_avg_rating", "min_rating_count", "rating_preference",
        "release_year", "min_release_year", "max_release_year", "max_year", "decade", "required_topics",
    }
    descriptive_parts = [
        f"{key}: {value}"
        for key, value in attrs.items()
        if key not in structured_keys and value
    ]
    query = ". ".join(descriptive_parts) or "movie"

    try:
        min_avg = float(attrs["min_avg_rating"]) if "min_avg_rating" in attrs else None
        min_count = int(attrs.get("min_rating_count", 0))
        if (min_avg is not None and not 0 <= min_avg <= 5) or min_count < 0:
            raise ValueError
    except (TypeError, ValueError):
        return {
            "retrieved_items": [],
            "messages": [AIMessage(content=(
                "Could you clarify the rating requirement? MovieLens averages run "
                "from 0 to 5, and the number of ratings must be a whole number of 0 or more."
            ))],
        }

    min_year = None
    max_year = None
    requested_year = str(attrs.get("release_year") or "").strip()
    decade = str(attrs.get("decade") or "").strip()

    if requested_year or decade:
        exact = re.fullmatch(r"\d{4}", requested_year)
        period = re.fullmatch(r"(\d{4})s(?:\s*[-–—]\s*(present))?", decade, re.I)

        if exact:
            min_year = max_year = int(requested_year)
        elif period and not requested_year:
            min_year = int(period.group(1))
            max_year = date.today().year if period.group(2) else min_year + 9
        else:
            return {
                "retrieved_items": [],
                "messages": [AIMessage(content="Which release year or decade do you mean?")],
            }

    earliest = str(attrs.get("min_release_year") or "").strip()
    if earliest:
        if not re.fullmatch(r"\d{4}", earliest):
            return {
                "retrieved_items": [],
                "messages": [AIMessage(content="What is the earliest release year to include?")],
            }

        earliest_year = int(earliest)
        min_year = earliest_year if min_year is None else max(min_year, earliest_year)

    latest = str(attrs.get("max_release_year", attrs.get("max_year")) or "").strip()
    if latest:
        if not re.fullmatch(r"\d{4}", latest):
            return {
                "retrieved_items": [],
                "messages": [AIMessage(content="What is the latest release year to include?")],
            }
        latest_year = int(latest)
        max_year = latest_year if max_year is None else min(max_year, latest_year)

    if min_year is not None and max_year is not None and min_year > max_year:
        return {
            "retrieved_items": [],
            "messages": [AIMessage(content=(
                f"Your earliest year is {min_year}, but your saved date range "
                f"ends in {max_year}. Which date preference should I keep?"
            ))],
        }

    search_options = {
        "rank_by_rating": not descriptive_parts,
        "skipped_movie_ids": state.get("skipped_movie_ids", []),
        "watched_titles": [
            title for title, note in preferences.feedback.items()
            if note.strip().casefold() in {"seen", "watched", "already seen", "already watched"}
        ],
        "min_avg_rating": min_avg,
        "min_rating_count": min_count,
        "prefer_high_rating": attrs.get("rating_preference") == "high",
        "required_topics": sorted(required_topics),
        "min_year": min_year,
        "max_year": max_year,
        "preferred_genres": preferences.genres,
        "excluded_genres": preferences.excluded_genres,
    }

    full_matches = retriever.invoke(query, **search_options)
    selected = [doc.metadata for doc in full_matches[:3]]
    """
    if len(selected) < 3 and len(preferences.genres) > 1:
        partial_matches = retriever.invoke(
            query,
            partial_genres=True,
            **search_options,
        )
        remaining = 3 - len(selected)
        selected.extend(doc.metadata for doc in partial_matches[:remaining])
    """


    if not selected:
        return {
            "retrieved_items": [],
            "messages": [AIMessage(content=(
                "I couldn't find a match among the movies I checked. "
                "Which preference could we loosen?"
            ))],
        }

    parser = PydanticOutputParser(pydantic_object=RecommendationResponse)
    facts = json.dumps([
    {
        "movie_id": movie["movie_id"],
        "title": movie["title"],
        "genres": movie["genres"],
        "user_tags": movie.get("tags", ""),
        "rating_count": movie.get("rating_count", 0),
        "avg_rating": movie.get("avg_rating") if movie.get("rating_count") else None,
    }
    for movie in selected
], ensure_ascii=False)
    messages = [
        SystemMessage(content="\n\n".join([
            RECOMMENDATION_SYSTEM_PROMPT,
            "Return one recommendation per selected movie. Copy its movie_id exactly.",
            parser.get_format_instructions(),
        ])),
        *state["messages"],
        ("user", (
            f"Saved preferences: {preferences.model_dump_json()}\n"
            f"Selected movies (movie_id | title | genres):\n{facts}"
        )),
    ]

    response, check = generate_verified((model | parser).invoke, messages, selected)
    if not check.ok:
        logging.getLogger(__name__).warning("Catalog verification failed after retry:\n%s", check.as_feedback())
    explanations = check.explanations
    summary = response.summary if response is not None else FALLBACK_SUMMARY

    cards = [
        {
            "movie_id": movie["movie_id"],
            "title": movie["title"],
            "genres": [genre.strip() for genre in movie["genres"].split(",")],
            "tags": movie.get("tags", ""),
            "avg_rating": movie.get("avg_rating"),
            "rating_count": movie.get("rating_count", 0),
            "explanation": explanations.get(str(movie["movie_id"])) or fallback_explanation(movie),
        }
        for movie in selected
    ]
    return {
        "retrieved_items": selected,
        "messages": [AIMessage(
            content=summary,
            additional_kwargs={"recommendations": cards},
        )],
    }