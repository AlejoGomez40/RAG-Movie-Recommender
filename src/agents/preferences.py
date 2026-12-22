from typing import Literal

from src.agents.schemas import UserPreferences


def apply_genre_change(preferences: UserPreferences, genre: str,
action: Literal["prefer", "avoid", "clear"],) -> UserPreferences:
    updated = preferences.model_copy(deep=True)


    for genres in (updated.genres, updated.excluded_genres):
        if genre in genres:
            genres.remove(genre)

    if action == "prefer":
        updated.genres.append(genre)
    elif action == "avoid":
        updated.excluded_genres.append(genre)

    return updated
