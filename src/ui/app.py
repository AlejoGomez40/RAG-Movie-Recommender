"""
Streamlit chat UI for the movie recommender.

State persistence: every browser session gets its own ``thread_id``.

The conversation and preferences are stored by the agent's LangGraph MemorySaver
under that id and read back with ``agent.get_state(config)``;

the UI itself keeps only the `thread_id` in `st.session_state` and in the URL
(``?thread=<id>&chats=<id>,<id>``), so a page refresh reopens the same session.
"""

import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

# `streamlit run src/ui/app.py` puts src/ui on the path, not the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.ui.agent_provider import build_agent, get_agent_mode
from src.ui import posters

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")


@st.cache_resource
def get_agent(mode: str):
    """One agent (and one MemorySaver) per server process, shared by all sessions."""
    return build_agent(mode)


def new_thread_id() -> str:
    return uuid.uuid4().hex[:12]


def session_config() -> Dict[str, Any]:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def load_state(agent) -> Dict[str, Any]:
    """Reads this session's checkpointed state from the agent's MemorySaver."""
    snapshot = agent.get_state(session_config())
    return snapshot.values if snapshot and snapshot.values else {}


def send(agent, text: str) -> None:
    text = text.strip()
    if not text:
        return
    # Show the user's message right away, then the spinner in the assistant's slot,
    # so the message stays visible while the agent is working on it.
    with st.chat_message("user"):
        st.markdown(text)
    try:
        with st.chat_message("assistant", avatar="🎬"), st.spinner("Thinking..."):
            agent.invoke({"messages": [HumanMessage(content=text)]}, config=session_config())
    except Exception as error:  # show agent failures in the UI instead of crashing
        st.session_state.last_error = f"{type(error).__name__}: {error}"


# --- rendering ---------------------------------------------------------------

def render_card_text(item: Dict[str, Any]) -> None:
    title = item.get("title", "Untitled")
    year = item.get("year")
    st.markdown(f"#### {title}" + (f" ({year})" if year else ""))

    genres: List[str] = item.get("genres") or []
    if genres:
        st.markdown(" ".join(f":blue-badge[{g}]" for g in genres))
    elif item.get("description"):
        st.caption(item["description"])

    if item.get("explanation"):
        st.markdown(f"**Why this movie:** {item['explanation']}")

    movie_id = item.get("movie_id") or item.get("item_id")
    if movie_id:
        st.caption(f"MovieLens ID {movie_id}")
    tags = item.get("tags")
    if tags:
        st.caption(f"User tags: {tags}")

    avg_rating = item.get("avg_rating")
    rating_count = item.get("rating_count", 0)
  
    if avg_rating is not None and rating_count:
        st.caption(f"Average rating: {avg_rating:.2f} ({rating_count} ratings)")


def render_recommendation(item: Dict[str, Any]) -> None:
    with st.container(border=True):
        poster = posters.poster_url(item.get("movie_id") or item.get("item_id"))
        if poster:
            image_column, text_column = st.columns([1, 3])
            image_column.image(poster, width="stretch")
            with text_column:
                render_card_text(item)
        else:
            render_card_text(item)


def catalog_movie_to_card(movie: Dict[str, Any]) -> Dict[str, Any]:
    """Turns a catalog movie from ``retrieved_items`` (vector store metadata:
    movie_id, 'Heat (1995)', 'Action, Crime') into the card format."""
    match = re.match(r"^(.*)\s+\((\d{4})\)$", str(movie.get("title", "")).strip())
    title, year = (match.group(1), match.group(2)) if match else (movie.get("title", "Untitled"), None)
    genres = movie.get("genres", [])
    tags = movie.get("tags", "")
    avg_rating = movie.get("avg_rating")
    rating_count = movie.get("rating_count", 0)

    if isinstance(genres, str):
        genres = [g.strip() for g in re.split(r"[,|]", genres) if g.strip()]
    return {"movie_id": movie.get("movie_id"), "title": title, "year": year, "genres": genres,
             "tags": tags, "avg_rating": avg_rating, "rating_count": rating_count}


def fallback_cards(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cards for the latest answer when the agent sends no structured recommendations.

    Uses the movies the recommendation node selected (``retrieved_items``), but only
    if the latest message is an answer from this turn's recommendation step.
    """
    history = state.get("messages", [])
    last_message = history[-1] if history else None
    if not isinstance(last_message, AIMessage) or last_message.additional_kwargs.get("recommendations"):
        return []
    if not state.get("ready_to_recommend"):
        return []
    return [catalog_movie_to_card(m) for m in state.get("retrieved_items") or []]


def render_message(message, extra_cards: List[Dict[str, Any]] | None = None) -> None:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage) and message.content:
        with st.chat_message("assistant", avatar="🎬"):
            st.markdown(message.content)
            # Structured recommendations from the agent first, otherwise the fallback cards.
            for item in message.additional_kwargs.get("recommendations") or extra_cards or []:
                render_recommendation(item)


def render_preferences(prefs: Dict[str, Any]) -> None:
    st.subheader("What I know so far")
    genres = prefs.get("genres") or []
    excluded = prefs.get("excluded_genres") or []
    attributes = prefs.get("key_attributes") or {}
    feedback = prefs.get("feedback") or {}

    if not (genres or excluded or attributes or feedback):
        st.caption("Nothing yet. Tell me what you like!")
        return
    if genres:
        st.markdown("**Likes:** " + " ".join(f":green-badge[{g}]" for g in genres))
    if excluded:
        st.markdown("**Avoids:** " + " ".join(f":red-badge[{g}]" for g in excluded))
    for key, value in attributes.items():
        st.markdown(f"**{key.replace('_', ' ').capitalize()}:** {value}")
    for title, note in feedback.items():
        st.markdown(f"**{title}:** {note}")


# --- page --------------------------------------------------------------------

mode = get_agent_mode()
agent = get_agent(mode)

THREAD_ID_PATTERN = re.compile(r"^[0-9a-f]{12}$")


def sync_url() -> None:
    """Writes the active thread_id and the conversation list into the URL,
    so a page refresh (or a bookmarked link) reopens the same sessions."""
    st.query_params["thread"] = st.session_state.thread_id
    st.query_params["chats"] = ",".join(st.session_state.thread_ids)


def restore_from_url() -> None:
    """Restores the sessions from the URL on first load, or starts a new one."""
    params = st.query_params
    active = params.get("thread", "")
    chats = [t for t in params.get("chats", "").split(",") if THREAD_ID_PATTERN.match(t)]
    if not THREAD_ID_PATTERN.match(active):
        active = chats[0] if chats else new_thread_id()
    if active not in chats:
        chats.insert(0, active)
    st.session_state.thread_id = active
    st.session_state.thread_ids = chats


if "thread_id" not in st.session_state:
    restore_from_url()
sync_url()

state = load_state(agent)
messages = state.get("messages", [])


def first_user_message(thread_id: str) -> str | None:
    """The first user message of a session, read from the MemorySaver (None if empty)."""
    snapshot = agent.get_state({"configurable": {"thread_id": thread_id}})
    history = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    return next((m.content for m in history if isinstance(m, HumanMessage)), None)


def session_label(thread_id: str) -> str:
    """Names a session after its first user message."""
    first = first_user_message(thread_id)
    if not first:
        return "New chat"
    return first if len(first) <= 28 else first[:27] + "…"


with st.sidebar:
    st.title("🎬 Movie Recommender")
    # Don't pile up empty sessions: while any chat is still empty, no new one is offered.
    has_empty_chat = any(first_user_message(t) is None for t in st.session_state.thread_ids)
    if not has_empty_chat and st.button("New conversation", width="stretch"):
        st.session_state.thread_id = new_thread_id()
        st.session_state.thread_ids.insert(0, st.session_state.thread_id)
        st.rerun()

    st.subheader("Conversations")
    for thread_id in st.session_state.thread_ids:
        active = thread_id == st.session_state.thread_id
        if st.button(
            session_label(thread_id),
            key=f"thread-{thread_id}",
            type="primary" if active else "secondary",
            width="stretch",
        ) and not active:
            st.session_state.thread_id = thread_id
            st.rerun()

    st.caption(f"Session (thread_id): `{st.session_state.thread_id}`")
    st.caption(f"Agent: {'mock (no LLM calls)' if mode != 'real' else 'LLM'}")
    if posters.is_enabled():
        st.caption(posters.TMDB_ATTRIBUTION)
    st.divider()
    render_preferences(state.get("user_preferences") or {})

st.title("What should I watch?")

if not messages:
    with st.chat_message("assistant", avatar="🎬"):
        st.markdown(
            "Hi! I'll help you find a movie from the MovieLens catalog. "
            "Tell me what you're in the mood for: a genre, a decade, or a movie you liked."
        )

cards_for_last_answer = fallback_cards(state)
for index, message in enumerate(messages):
    is_last = index == len(messages) - 1
    render_message(message, cards_for_last_answer if is_last else None)

if error := st.session_state.pop("last_error", None):
    st.error(f"Something went wrong: {error}")

# Quick replies for the latest assistant message (clarifying options).
last = messages[-1] if messages else None
options = last.additional_kwargs.get("options", []) if isinstance(last, AIMessage) else []
if options:
    # Pills size to their text and wrap onto a new line, so long options are shown in full.
    choice = st.pills(
        "Quick replies",
        options,
        selection_mode="single",
        key=f"options-{len(messages)}",
        label_visibility="collapsed",
    )
    if choice:
        send(agent, choice)
        st.rerun()

if prompt := st.chat_input("e.g. a funny sci-fi movie from the 80s"):
    send(agent, prompt)
    st.rerun()
