"""
Mock Agent

It is a real LangGraph StateGraph compiled with a MemorySaver checkpointer, so
the UI talks to it exactly as it will talk to the real agent:

All suggested movies are real MovieLens rows (movieId, title, genres), so the cards look like real ones.

UI contract (TBD/Changed)
"""

import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.state import AgentState

# A handful of real MovieLens rows (movieId, title, genres) from movies.csv.
MOCK_CATALOG: List[Dict[str, Any]] = [
    {"movie_id": "1", "title": "Toy Story (1995)", "genres": "Adventure|Animation|Children|Comedy|Fantasy"},
    {"movie_id": "6", "title": "Heat (1995)", "genres": "Action|Crime|Thriller"},
    {"movie_id": "260", "title": "Star Wars: Episode IV - A New Hope (1977)", "genres": "Action|Adventure|Sci-Fi"},
    {"movie_id": "296", "title": "Pulp Fiction (1994)", "genres": "Comedy|Crime|Drama|Thriller"},
    {"movie_id": "318", "title": "Shawshank Redemption, The (1994)", "genres": "Crime|Drama"},
    {"movie_id": "356", "title": "Forrest Gump (1994)", "genres": "Comedy|Drama|Romance|War"},
    {"movie_id": "588", "title": "Aladdin (1992)", "genres": "Adventure|Animation|Children|Comedy|Musical"},
    {"movie_id": "1136", "title": "Monty Python and the Holy Grail (1975)", "genres": "Adventure|Comedy|Fantasy"},
    {"movie_id": "1258", "title": "Shining, The (1980)", "genres": "Horror"},
    {"movie_id": "1270", "title": "Back to the Future (1985)", "genres": "Adventure|Comedy|Sci-Fi"},
    {"movie_id": "1307", "title": "When Harry Met Sally... (1989)", "genres": "Comedy|Romance"},
    {"movie_id": "1704", "title": "Good Will Hunting (1997)", "genres": "Drama|Romance"},
    {"movie_id": "1997", "title": "Exorcist, The (1973)", "genres": "Horror|Mystery"},
    {"movie_id": "2571", "title": "Matrix, The (1999)", "genres": "Action|Sci-Fi|Thriller"},
    {"movie_id": "2959", "title": "Fight Club (1999)", "genres": "Action|Crime|Drama|Thriller"},
    {"movie_id": "4973", "title": "Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)", "genres": "Comedy|Romance"},
    {"movie_id": "4993", "title": "Lord of the Rings: The Fellowship of the Ring, The (2001)", "genres": "Adventure|Fantasy"},
    {"movie_id": "6377", "title": "Finding Nemo (2003)", "genres": "Adventure|Animation|Children|Comedy"},
    {"movie_id": "8961", "title": "Incredibles, The (2004)", "genres": "Action|Adventure|Animation|Children|Comedy"},
    {"movie_id": "79132", "title": "Inception (2010)", "genres": "Action|Crime|Drama|Mystery|Sci-Fi|Thriller|IMAX"},
]

# Words in a user message that map to a MovieLens genre.
GENRE_KEYWORDS: Dict[str, str] = {
    "action": "Action", "adventure": "Adventure", "animation": "Animation",
    "animated": "Animation", "cartoon": "Animation", "kids": "Children",
    "children": "Children", "family": "Children", "comedy": "Comedy",
    "comedies": "Comedy", "funny": "Comedy", "crime": "Crime", "drama": "Drama",
    "fantasy": "Fantasy", "horror": "Horror", "scary": "Horror",
    "mystery": "Mystery", "romance": "Romance", "romantic": "Romance",
    "sci-fi": "Sci-Fi", "scifi": "Sci-Fi", "science fiction": "Sci-Fi",
    "thriller": "Thriller", "war": "War", "musical": "Musical",
}

GENRE_OPTIONS = ["Comedy", "Sci-Fi", "Drama", "Horror", "Animation", "Surprise me"]
NEGATION = re.compile(r"\b(no|not|without|avoid|hate|don't like|dont like|except)\b")
MAX_RECOMMENDATIONS = 3


def _split_title(title: str) -> tuple[str, Optional[str]]:
    """'Heat (1995)' -> ('Heat', '1995')."""
    match = re.match(r"^(.*)\s+\((\d{4})\)$", title.strip())
    return (match.group(1), match.group(2)) if match else (title, None)


def _parse_decade(text: str) -> Optional[str]:
    """Finds '1990s', '90s' or "90's" in the text and returns e.g. '1990s'."""
    match = re.search(r"\b(19|20)?(\d)0'?s\b", text)
    if not match:
        return None
    century = match.group(1) or ("20" if match.group(2) in "012" else "19")
    return f"{century}{match.group(2)}0s"


def _update_preferences(prefs: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Applies the genres/decade mentioned in one user message to the saved preferences."""
    prefs = {
        "genres": list(prefs.get("genres", [])),
        "excluded_genres": list(prefs.get("excluded_genres", [])),
        "key_attributes": dict(prefs.get("key_attributes", {})),
        "seen_movie_ids": list(prefs.get("seen_movie_ids", [])),
    }
    lowered = text.lower()

    # Split into clauses so "comedy but no horror" handles each part separately.
    for clause in re.split(r",|\bbut\b|\band\b|;", lowered):
        negated = bool(NEGATION.search(clause))
        for keyword, genre in GENRE_KEYWORDS.items():
            if re.search(rf"\b{re.escape(keyword)}\b", clause):
                add_to, remove_from = (
                    (prefs["excluded_genres"], prefs["genres"]) if negated
                    else (prefs["genres"], prefs["excluded_genres"])
                )
                if genre in remove_from:
                    remove_from.remove(genre)
                if genre not in add_to:
                    add_to.append(genre)

    decade = _parse_decade(lowered)
    if decade:
        prefs["key_attributes"]["decade"] = decade
    return prefs


def _matches(movie: Dict[str, Any], prefs: Dict[str, Any], skip_seen: bool) -> bool:
    genres = movie["genres"].split("|")
    if any(g in genres for g in prefs["excluded_genres"]):
        return False
    if skip_seen and movie["movie_id"] in prefs["seen_movie_ids"]:
        return False
    decade = prefs["key_attributes"].get("decade")
    _, year = _split_title(movie["title"])
    if decade and (not year or year[:3] != decade[:3]):
        return False
    return True


def _recommend(prefs: Dict[str, Any], skip_seen: bool) -> List[Dict[str, Any]]:
    """Ranks catalog movies by how many preferred genres they share.

    Already shown movies are skipped only when the user asks for something else,
    so refining ("but from the 80s") can still show an earlier match.
    """
    candidates = [m for m in MOCK_CATALOG if _matches(m, prefs, skip_seen)]
    wanted = set(prefs["genres"])
    candidates.sort(key=lambda m: len(wanted & set(m["genres"].split("|"))), reverse=True)
    if wanted:
        candidates = [m for m in candidates if wanted & set(m["genres"].split("|"))]

    items = []
    for movie in candidates[:MAX_RECOMMENDATIONS]:
        name, year = _split_title(movie["title"])
        genres = movie["genres"].split("|")
        reasons = []
        shared = [g for g in genres if g in wanted]
        if shared:
            reasons.append(f"it matches the genres you asked for ({', '.join(shared)})")
        else:
            reasons.append("you asked to be surprised, and it is a well-known catalog title")
        if prefs["key_attributes"].get("decade"):
            reasons.append(f"it was released in {year}, matching your {prefs['key_attributes']['decade']} preference")
        if prefs["excluded_genres"]:
            reasons.append(f"it contains none of the genres you want to avoid ({', '.join(prefs['excluded_genres'])})")
        items.append({
            "movie_id": movie["movie_id"],
            "title": name,
            "year": year,
            "genres": genres,
            "description": f"{name} ({year}) · {', '.join(genres)}",
            "explanation": "Recommended because " + "; ".join(reasons) + ".",
        })
    return items


def mock_recommender_node(state: AgentState) -> Dict[str, Any]:
    """Single node: update preferences, then either ask a question or recommend."""
    messages: List[BaseMessage] = list(state.get("messages", []))
    last_user = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    text = last_user.content if last_user else ""
    lowered = text.lower()

    saved = state.get("user_preferences") or {}
    if "start over" in lowered:
        saved = {}
    prefs = _update_preferences(saved, text)
    if "any decade" in lowered:
        prefs["key_attributes"].pop("decade", None)

    surprise = "surprise" in lowered
    wants_more = bool(re.search(r"\b(something else|more|other|different|any decade)\b", lowered))

    if not prefs["genres"] and not surprise and not wants_more:
        reply = AIMessage(
            content="Happy to help you find a movie! What are you in the mood for?",
            additional_kwargs={"options": GENRE_OPTIONS},
        )
        return {"messages": [reply], "user_preferences": prefs}

    items = _recommend(prefs, skip_seen=wants_more)
    if not items:
        reply = AIMessage(
            content=(
                "I couldn't find more movies matching all of your preferences. "
                "Would you like to loosen one of them?"
            ),
            additional_kwargs={"options": ["Any decade", "Start over", "Surprise me"]},
        )
        return {"messages": [reply], "user_preferences": prefs}

    prefs["seen_movie_ids"] += [
        item["movie_id"] for item in items if item["movie_id"] not in prefs["seen_movie_ids"]
    ]
    reply = AIMessage(
        content=(
            "Here is a movie I think you'll like:" if len(items) == 1
            else f"Here are {len(items)} movies I think you'll like:"
        ),
        additional_kwargs={
            "recommendations": items,
            "options": ["Something else", "Only from the 1990s", "No horror"],
        },
    )
    return {"messages": [reply], "user_preferences": prefs, "retrieved_items": items}


def build_mock_agent(checkpointer: Optional[BaseCheckpointSaver] = None):
    """Compiles the mock graph with a MemorySaver, mirroring create_agent()."""
    builder = StateGraph(AgentState)
    builder.add_node("mock_recommender", mock_recommender_node)
    builder.add_edge(START, "mock_recommender")
    builder.add_edge("mock_recommender", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())
