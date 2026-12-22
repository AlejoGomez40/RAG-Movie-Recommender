"""
Output guardrails: check what the bot says before the user sees it.

1. Catalog verification (used inside recommendation_node, right after the LLM answers):
   every recommendation must belong to a retrieved movie, with the right title.
2. Formatting + safety (used by output_guardrail_node, after the answer is built):
   no empty / huge / raw-JSON text, every card has an explanation, no insults,
   no leaked system prompt. Problems are repaired, not just reported.
"""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable, Dict, List, Optional, Tuple

MAX_SUMMARY_CHARS = 1200
MAX_EXPLANATION_CHARS = 600
LEAK_SHINGLE_WORDS = 8          # 8 words in a row copied from a system prompt = leak
TITLE_MATCH_RATIO = 0.85        # how similar the LLM's title must be to the catalog title

FALLBACK_SUMMARY = "Here are some movies that match what you're looking for."
FALLBACK_REPLY = "Sorry, I couldn't put that answer together properly. Could you tell me again what you're looking for?"


# ------------------------------------------------------------------ 1. catalog verification
def _normalize_title(title: str) -> str:
    title = re.sub(r"\s*\([^)]*\)", "", title or "")              # "Heat (1995)" -> "Heat"
    title = re.sub(r"^(.*), (The|A|An)$", r"\2 \1", title.strip())  # "Matrix, The" -> "The Matrix"
    words = re.findall(r"[a-z0-9]+", title.lower())
    if words and words[0] in {"the", "a", "an"}:                  # "The Matrix" == "Matrix"
        words = words[1:]
    return " ".join(words)


def titles_match(llm_title: str, catalog_title: str) -> bool:
    a, b = _normalize_title(llm_title), _normalize_title(catalog_title)
    return a == b or SequenceMatcher(None, a, b).ratio() >= TITLE_MATCH_RATIO


@dataclass
class CatalogCheck:
    unknown_ids: List[str] = field(default_factory=list)        # LLM invented / not retrieved
    missing_ids: List[str] = field(default_factory=list)        # retrieved but not explained
    title_mismatches: List[Tuple[str, str, str]] = field(default_factory=list)  # (id, llm title, catalog title)
    explanations: Dict[str, str] = field(default_factory=dict)  # only verified ones: movie_id -> explanation

    @property
    def ok(self) -> bool:
        return not (self.unknown_ids or self.missing_ids or self.title_mismatches)

    def as_feedback(self) -> str:
        """Message for a retry, telling the LLM exactly what was wrong."""
        lines = ["Your previous answer did not match the selected movies:"]

        if self.unknown_ids:
            lines.append(f"- these movie_ids were not in the list: {', '.join(self.unknown_ids)}")

        if self.missing_ids:
            lines.append(f"- these movie_ids had no recommendation: {', '.join(self.missing_ids)}")

        for movie_id, got, expected in self.title_mismatches:
            lines.append(f"- movie_id {movie_id} is '{expected}', not '{got}'")

        lines.append("Return exactly one recommendation per selected movie, copying movie_id and title exactly.")
        return "\n".join(lines)


def verify_recommendations(response, selected: List[dict]) -> CatalogCheck:
    """Compare the LLM's RecommendationResponse with the movies it was allowed to recommend."""
    catalog = {str(m["movie_id"]): m for m in selected}
    check = CatalogCheck()
    seen = set()
    for item in response.recommendations:
        movie_id = str(item.movie_id) if item.movie_id is not None else ""
        if movie_id not in catalog:
            check.unknown_ids.append(movie_id or "<none>")
            continue
        if not titles_match(item.title, catalog[movie_id]["title"]):
            check.title_mismatches.append((movie_id, item.title, catalog[movie_id]["title"]))
            continue  # the explanation may describe a different movie: don't use it
        if movie_id not in seen and item.explanation and item.explanation.strip():
            check.explanations[movie_id] = item.explanation.strip()
            seen.add(movie_id)
    check.missing_ids = [movie_id for movie_id in catalog if movie_id not in seen
                         and movie_id not in {m[0] for m in check.title_mismatches}]
    return check


def fallback_explanation(movie: dict) -> str:
    """Plain, always-true explanation built only from catalog facts."""
    genres = ", ".join(g.strip() for g in str(movie.get("genres", "")).replace("|", ",").split(",") if g.strip())
    text = f"A {genres} movie that matches your preferences." if genres else "A movie that matches your preferences."
    if movie.get("rating_count") and movie.get("avg_rating") is not None:
        text += f" Rated {float(movie['avg_rating']):.1f}/5 by {int(movie['rating_count'])} MovieLens users."
    return text


def generate_verified(invoke: Callable[[list], object], messages: list, selected: List[dict],
                      max_retries: int = 1) -> Tuple[Optional[object], CatalogCheck]:
    """Call the LLM, verify against the catalog, retry with feedback if needed.

    invoke: e.g. (model | parser).invoke
    Returns (response or None if parsing kept failing, check of the last attempt).
    """
    response, check = None, CatalogCheck(missing_ids=[str(m["movie_id"]) for m in selected])
    attempt_messages = list(messages)
    for _ in range(max_retries + 1):
        try:
            candidate = invoke(attempt_messages)
        except Exception as error:  # e.g. OutputParserException: the LLM did not return valid JSON
            attempt_messages = list(messages) + [("user", f"Your previous answer was not valid JSON ({type(error).__name__}). "
                                                           "Follow the format instructions exactly.")]
            continue
        candidate_check = verify_recommendations(candidate, selected)
        if response is None or len(candidate_check.explanations) >= len(check.explanations):
            response, check = candidate, candidate_check
        if check.ok:
            break
        attempt_messages = list(messages) + [("user", check.as_feedback())]
    return response, check


# ------------------------------------------------------------------ 2. formatting + safety
def _looks_like_raw_output(text: str) -> bool:
    stripped = text.strip()
    return (stripped.startswith(("{", "[")) or "```" in stripped
            or '"movie_id"' in stripped or '"recommendations"' in stripped)


def _shingles(text: str, n: int = LEAK_SHINGLE_WORDS) -> set:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class OutputGuardRails:
    """Checks and repairs the assistant's final message.

    is_abusive: text -> True if the text insults or attacks someone (e.g. a ProfanityGuardrail check)
    secret_texts: system prompts that must never appear in an answer
    """

    def __init__(self,
                 is_abusive: Callable[[str], bool],
                 secret_texts: List[str]):

        self.is_abusive = is_abusive
        self._secret_shingles = set().union(*(_shingles(t) for t in secret_texts if t)) if secret_texts else set()

    def leaks_prompt(self, text: str) -> bool:
        return bool(self._secret_shingles & _shingles(text))

    def _text_problem(self, text: str, max_chars: int) -> Optional[str]:

        if not text or not text.strip():
            return "empty"

        if len(text) > max_chars:
            return "too_long"

        if _looks_like_raw_output(text):
            return "raw_json"

        if self.leaks_prompt(text):
            return "prompt_leak"

        if self.is_abusive(text):
            return "abusive"

        return None

    def check(self, content: str, cards: Optional[List[dict]]) -> Tuple[str, Optional[List[dict]], List[str]]:
        """Returns (safe content, safe cards, list of problems found)."""
        problems = []

        fixed_cards = None
        if cards is not None:
            fixed_cards, seen = [], set()

            for card in cards:
                movie_id = str(card.get("movie_id"))

                if movie_id in seen:
                    problems.append(f"duplicate_card:{movie_id}")
                    continue

                seen.add(movie_id)
                card = dict(card)
                problem = self._text_problem(card.get("explanation", ""), MAX_EXPLANATION_CHARS)

                if problem:
                    problems.append(f"explanation_{problem}:{movie_id}")
                    card["explanation"] = fallback_explanation(card)

                fixed_cards.append(card)

        problem = self._text_problem(content, MAX_SUMMARY_CHARS)

        if problem:
            problems.append(f"content_{problem}")
            content = FALLBACK_SUMMARY if fixed_cards else FALLBACK_REPLY

        return content, fixed_cards, problems