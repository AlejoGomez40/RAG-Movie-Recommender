"""
Movie posters from TMDB for the recommendation cards.

MovieLens' links.csv maps each movieId to a TMDB id. For a shown movie we ask
the TMDB API for its poster path and build the image URL. Results are cached,
so every movie is looked up at most once per server process.

Needs TMDB_API_KEY in .env (a v3 API key or a v4 read access token). Without a
key, or if TMDB does not answer, cards are shown without a poster.
"""

import csv
import json
import os
import ssl
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Dict, Optional

from src.utils import config

TMDB_API_URL = "https://api.themoviedb.org/3/movie/{tmdb_id}"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w342{poster_path}"
TMDB_ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."
TIMEOUT_SECONDS = 4


def _ssl_context() -> ssl.SSLContext:
    """Uses certifi's certificates if available: Python from python.org on macOS
    has no system certificates by default, so HTTPS requests would fail."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _api_key() -> str:
    return os.getenv("TMDB_API_KEY", "").strip()


def is_enabled() -> bool:
    return bool(_api_key())


@lru_cache(maxsize=1)
def _tmdb_ids() -> Dict[str, str]:
    """movieId -> tmdbId from data/raw/links.csv (empty if the file is missing)."""
    path = config.RAW_DATA_PATH / "links.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["movieId"]: row["tmdbId"] for row in csv.DictReader(f) if row.get("tmdbId")}


def _request(tmdb_id: str) -> dict:
    key = _api_key()
    url = TMDB_API_URL.format(tmdb_id=urllib.parse.quote(tmdb_id))
    headers = {"Accept": "application/json"}
    if key.startswith("eyJ"):  # v4 read access token
        headers["Authorization"] = f"Bearer {key}"
    else:  # v3 API key
        url += "?" + urllib.parse.urlencode({"api_key": key})
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS, context=_ssl_context()) as response:
        return json.load(response)


@lru_cache(maxsize=2048)
def poster_url(movie_id: Optional[str]) -> Optional[str]:
    """Poster image URL for a MovieLens movieId, or None if there is none."""
    if not movie_id or not is_enabled():
        return None
    tmdb_id = _tmdb_ids().get(str(movie_id))
    if not tmdb_id:
        return None
    try:
        poster_path = _request(tmdb_id).get("poster_path")
    except Exception:  # no network, wrong key, unknown movie: show the card without a poster
        return None
    return TMDB_IMAGE_URL.format(poster_path=poster_path) if poster_path else None
