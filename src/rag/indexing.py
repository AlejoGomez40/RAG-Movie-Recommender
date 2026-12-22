"""
Dataset ingestion, Document conversion, and Chroma vector database indexing.
"""

from collections import Counter, defaultdict
import csv
import os
import re
import shutil
from typing import Dict, Optional, Tuple
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import json
from src.utils import config


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initializes and returns the local HuggingFace embedding model.
    """
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def _load_ratings_stats(ratings_path: str) -> Dict[str, Tuple[int, float]]:
    """
    Aggregates rating count and average rating per movieId from ratings.csv.
    """
    if not os.path.exists(ratings_path):
        print(f"Warning: {ratings_path} not found. Indexing without popularity stats.")
        return {}

    counts: Dict[str, int] = defaultdict(int)
    sums: Dict[str, float] = defaultdict(float)

    print("Loading ratings.csv...")
    with open(ratings_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            movie_id = row[1].strip()
            try:
                rating = float(row[2])
            except ValueError:
                continue
            counts[movie_id] += 1
            sums[movie_id] += rating

    return {
        mid: (cnt, round(sums[mid] / cnt, 2))
        for mid, cnt in counts.items()
        if cnt > 0
    }


def _load_top_tags(tags_path: str, top_n: int = 5) -> Dict[str, str]:
    """
    Extracts the top N most frequent user tags per movieId from tags.csv.
    """
    if not os.path.exists(tags_path):
        print(f"Warning: {tags_path} not found. Indexing without user tags.")
        return {}

    tag_counters: Dict[str, Counter] = defaultdict(Counter)

    print("Loading tags.csv...")
    with open(tags_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            movie_id = row[1].strip()
            tag = row[2].strip().lower()
            if len(tag) > 1:
                tag_counters[movie_id][tag] += 1

    return {
        mid: ", ".join(tag for tag, _ in counter.most_common(top_n))
        for mid, counter in tag_counters.items()
    }


def index_dataset(raw_file_path: Optional[str] = None) -> Chroma:
    """
    Loads raw dataset, converts items into Documents with popularity and tag enrichment,
    creates embeddings, and persists them into the vector database.
    """
    base_path = raw_file_path or str(config.RAW_DATA_PATH)
    if os.path.isdir(base_path):
        raw_dir = base_path
        movies_path = os.path.join(raw_dir, "movies.csv")
    else:
        movies_path = base_path
        raw_dir = os.path.dirname(movies_path)

    ratings_stats = _load_ratings_stats(os.path.join(raw_dir, "ratings.csv"))
    top_tags_map = _load_top_tags(os.path.join(raw_dir, "tags.csv"), top_n=5)
    tag_counts = Counter(
        tag.strip().casefold()
        for movie_tags in top_tags_map.values()
        for tag in movie_tags.split(",")
        if tag.strip()
    )

    tags_path = config.DATA_DIR / "tag_dictionary.json"
    tags_path.write_text(
        json.dumps(dict(sorted(tag_counts.items())), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    documents = []
    with open(movies_path, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            movie_id = str(row.get("movieId", "")).strip()
            title = str(row.get("title", "")).strip()
            genres = str(row.get("genres", "")).strip().replace("|", ", ")

            year_match = re.search(r"\((\d{4})\)$", title)
            release_year = int(year_match.group(1)) if year_match else -1

            rating_count, avg_rating = ratings_stats.get(movie_id, (0, 0.0))
            top_tags = top_tags_map.get(movie_id, "")

            content = f"Title: {title}. Genres: {genres}."
            if top_tags:
                content += f" Tags: {top_tags}."

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "movie_id": movie_id,
                        "title": title,
                        "genres": genres,
                        "year": release_year,
                        "rating_count": rating_count,
                        "avg_rating": avg_rating,
                        "tags": top_tags,
                    },
                )
            )

    vector_store_dir = str(config.VECTOR_STORE_PATH)
    if os.path.exists(vector_store_dir):
        shutil.rmtree(vector_store_dir)

    vector_store = Chroma(
        embedding_function=get_embeddings(),
        persist_directory=vector_store_dir,
    )
    batch_size = 5000
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        vector_store.add_documents(batch)
        print(f"Indexed {min(i + batch_size, len(documents))}/{len(documents)} movies...")

    return vector_store

if __name__ == "__main__":
    index_dataset()