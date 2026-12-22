"""
Catalog vector retriever interface for grounded item search with popularity ranking.
"""

import re
from typing import List
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from src.rag.indexing import get_embeddings
from src.utils import config


def weighted_rating(movie: dict) -> float:
    """Shrink sparse MovieLens averages toward 3.5 using 100 prior ratings."""
    count = int(movie.get("rating_count", 0))
    if not count:
        return 0.0
    return (count * float(movie["avg_rating"]) + 350.0) / (count + 100)


def normalized_title(title: str) -> str:
    """Compare user and MovieLens titles, keeping any supplied release year."""
    title = " ".join(title.casefold().split())
    return re.sub(r"^(.+), (the|an|a)(?= \(\d{4}\)$|$)", r"\2 \1", title)


class MovieLensRetriever(BaseRetriever):
    """
    Retriever that filters out obscure movies using rating counts and re-ranks
    semantic candidates by blending similarity, popularity, and average rating.
    """

    vectorstore: Chroma
    k: int = 20
    min_ratings: int = 50

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        min_avg_rating: float | None = None,
        min_rating_count: int = 0,
        prefer_high_rating: bool = False,
        required_topics: list[str] | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        preferred_genres: list[str] | None = None,
        excluded_genres: list[str] | None = None,
        partial_genres: bool = False,
        rank_by_rating: bool = False,
        skipped_movie_ids: list[str] | None = None,
        watched_titles: list[str] | None = None,
    ) -> List[Document]:
        fetch_k = max(60, self.k * 4)

        # An average is meaningful only if the movie has at least one rating.
        required_count = max(min_rating_count, int(min_avg_rating is not None))
        topic_filters = [
          {"$contains": topic} for topic in (required_topics or [])
        ]

        where_document = None
        if len(topic_filters) == 1:
            where_document = topic_filters[0]
        elif len(topic_filters) > 1:
            where_document = {"$and": topic_filters}

        preferred = {g.casefold() for g in (preferred_genres or [])}
        excluded = {g.casefold() for g in (excluded_genres or [])}
        topics = {t.casefold() for t in (required_topics or [])}

        skipped = set(skipped_movie_ids or [])
        watched = {normalized_title(title) for title in (watched_titles or [])}

        def search(count_floor: int):
            conditions = []
            if count_floor > 0:
                conditions.append({"rating_count": {"$gte": count_floor}})
            if min_avg_rating is not None:
                conditions.append({"avg_rating": {"$gte": min_avg_rating}})

            if min_year is not None:
                conditions.append({"year": {"$gte": min_year}})
            if max_year is not None:
                if min_year is None:
                    # The index stores -1 for movies with an unknown release year.
                    conditions.append({"year": {"$gt": 0}})
                conditions.append({"year": {"$lte": max_year}})
            where = None
            if len(conditions) == 1:
                where = conditions[0]
            elif len(conditions) > 1:
                where = {"$and": conditions}


            catalog = self.vectorstore.get(
                where=where,
                where_document=where_document,
                include=["metadatas"],
            )

            eligible_movies = {}
            for doc_id, movie in zip(catalog["ids"], catalog["metadatas"]):
                if str(movie["movie_id"]) in skipped:
                    continue
                if watched:
                    title = normalized_title(movie["title"])
                    if title in watched or re.sub(r" \(\d{4}\)$", "", title) in watched:
                        continue
                genres = {
                    g.strip().casefold() for g in movie["genres"].split(",")
                }
                if genres & excluded:
                    continue

                if partial_genres:
                    if genres.isdisjoint(preferred) or preferred.issubset(genres):
                        continue
                elif not preferred.issubset(genres):
                    continue

                tags = {
                    t.strip().casefold() for t in movie.get("tags", "").split(",")
                }
                if not topics.issubset(tags):
                    continue

                eligible_movies[doc_id] = movie

            if not eligible_movies:
                return []

            if rank_by_rating:
                best = sorted(
                    eligible_movies.values(),
                    key=lambda movie: (
                        -weighted_rating(movie), -movie.get("rating_count", 0), movie["title"]
                    ),
                )[:self.k]
                return [(Document(page_content=m["title"], metadata=m), 0.0) for m in best]

            return self.vectorstore.similarity_search_with_score(
                query,
                k=min(fetch_k, len(eligible_movies)),
                ids=list(eligible_movies),
            )


        # Initially prefer movies with at least the app's usual 50 ratings.
        initial_count = max(self.min_ratings, required_count)
        results = search(initial_count)

        # Relax only the app's default. Keep every minimum the user requested.
        if len(results) < self.k and initial_count > required_count:
            seen_ids = {doc.metadata["movie_id"] for doc, _ in results}
            for doc, distance in search(required_count):
                movie_id = doc.metadata["movie_id"]
                if movie_id not in seen_ids:
                    results.append((doc, distance))
                    seen_ids.add(movie_id)

        def combined_score(item) -> float:
            doc, distance = item
            quality = weighted_rating(doc.metadata) / 5.0
            if rank_by_rating:
                return quality

            similarity = max(0.0, 1.0 - float(distance) / 2.0)
            quality_weight = 0.40 if prefer_high_rating else 0.25
            return (1.0 - quality_weight) * similarity + quality_weight * quality

        ranked = sorted(results, key=combined_score, reverse=True)
        return [doc for doc, _ in ranked[:self.k]]


def get_retriever(k: int = 20) -> BaseRetriever:
    """
    Loads existing vector store from disk and returns the popularity-aware retriever.
    """
    vectorstore = Chroma(
        persist_directory=str(config.VECTOR_STORE_PATH),
        embedding_function=get_embeddings(),
    )
    return MovieLensRetriever(vectorstore=vectorstore, k=k, min_ratings=50)


if __name__ == "__main__":
    retriever = get_retriever(k=5)
    results = retriever.invoke("Genres: Comedy")
    for doc in results:
        print(doc.page_content, "|", doc.metadata)