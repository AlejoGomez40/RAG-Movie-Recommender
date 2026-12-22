"""Relevance guardrail: is the message about movie recommendations?

Score = probability that the message is OFF-topic (high = block), from a hybrid of
  - BM25 on whole words          (good at exact terms: titles, genres, "movie")
  - TF-IDF on character n-grams  (survives typos: "recomend a moive")
(weighted 30/70: character n-grams did better on short messages in testing).
Each one compares the message with IN_DOMAIN and OFF_DOMAIN examples
(relevance_corpus.py) and asks: which side does it look more like?

No model download, no extra libraries (only numpy, which you already have).

Usage:
    guard = RelevanceGuardrail(HybridRelevanceScorer())
    result = guard.check("what's the weather tomorrow")   # BLOCK
"""
import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional

from src.guardrails.base import Decision, GuardrailResult, ModelGuardrail
from src.guardrails.relevance_corpus import IN_DOMAIN, OFF_DOMAIN

_STOPWORDS = set("""
a an the and or but if of to in on at for with about from by as is are was were be been am
i me my we our you your he she it its they them this that these those there here what which
who whom how when where why can could would should will do does did have has had please
just so some any all very really too also not no yes something anything one ones get got
want like need give tell show let lets im i'm it's that's what's
""".split())


def _words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        if w in _STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # movies -> movie, films -> film
        out.append(w)
    return out


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    grams = []
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        w = f" {w} "
        for n in range(n_min, n_max + 1):
            grams.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return grams


class _BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: List[str]) -> List[float]:
        out = []
        for doc, length in zip(self.docs, self.lens):
            s = 0.0
            for t in query:
                if t in doc:
                    tf = doc[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


class _CharTfidf:
    def __init__(self, docs: List[str]):
        grams = [Counter(_char_ngrams(d)) for d in docs]
        df = Counter(g for c in grams for g in c)
        n = len(docs)
        self.idf = {g: math.log((1 + n) / (1 + f)) + 1 for g, f in df.items()}
        self.vecs = [self._vec(c) for c in grams]

    def _vec(self, counts: Counter) -> dict:
        v = {g: (1 + math.log(c)) * self.idf.get(g, 0.0) for g, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def scores(self, text: str) -> List[float]:
        q = self._vec(Counter(_char_ngrams(text)))
        return [sum(w * d.get(g, 0.0) for g, w in q.items()) for d in self.vecs]


def _top_k_mean(values: Iterable[float], k: int) -> float:
    top = sorted(values, reverse=True)[:k]
    return sum(top) / len(top) if top else 0.0


class HybridRelevanceScorer:
    """text -> off-topic probability (0 = clearly about movies, 1 = clearly not, 0.5 = no idea)."""

    def __init__(self, in_domain: Optional[List[str]] = None, off_domain: Optional[List[str]] = None,
                 bm25_weight: float = 0.3, k: int = 3):
        self.in_domain = list(in_domain or IN_DOMAIN)
        self.off_domain = list(off_domain or OFF_DOMAIN)
        docs = self.in_domain + self.off_domain
        self._n_in = len(self.in_domain)
        self._bm25 = _BM25([_words(d) for d in docs])
        self._chars = _CharTfidf(docs)
        self.bm25_weight = bm25_weight
        self.k = k

    def _off_share(self, scores: List[float]) -> float:
        s_in = _top_k_mean(scores[:self._n_in], self.k)
        s_out = _top_k_mean(scores[self._n_in:], self.k)
        return 0.5 if s_in + s_out == 0 else s_out / (s_in + s_out)

    def parts(self, text: str) -> dict:
        """Both signals separately, handy for debugging."""
        return {"bm25": self._off_share(self._bm25.scores(_words(text))),
                "char_tfidf": self._off_share(self._chars.scores(text))}

    def __call__(self, text: str) -> float:
        p = self.parts(text)
        return self.bm25_weight * p["bm25"] + (1 - self.bm25_weight) * p["char_tfidf"]


_SMALL_TALK = re.compile(
    r"^\s*(?:hi|hey|hello|yo|thanks?|thank you|thx|ty|ok|okay|cool|nice|great|perfect|awesome|"
    r"yes|yeah|yep|no|nope|nah|sure|lol|haha|another one|one more|more like (?:that|this)|"
    r"sounds good|the (?:first|second|third|last) one)(?:\s+(?:please|pls|thanks?|mate|bot))?[\s!.?]*$",
    re.I)
_MOVIE_WORD = re.compile(
    r"\b(?:movies?|films?|cinema|sequels?|prequels?|trilogy|trailers?|rom-?coms?|documentar(?:y|ies)|"
    r"anime|blockbusters?|screenplay|box office|oscars?|imdb|netflix|disney\+?|hbo|pixar|marvel)\b", re.I)


def _title_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def load_movie_titles(csv_path) -> set:
    """Titles from a MovieLens movies.csv ("Matrix, The (1999)" -> "the matrix").

    Keeps titles with at least one real (non-filler) word of 4+ letters; titles with only
    filler words ("Tell Me", "It") are dropped. Single-word titles are only used together
    with movie context, see RelevanceGuardrail._mentions_title.
    Returns an empty set if the file does not exist, so the bot still runs without it.
    """

    path = Path(csv_path)
    if not path.exists():
        return set()

    titles = set()

    with open(path, encoding="utf-8") as f:

        for row in csv.DictReader(f):
            title = re.sub(r"\s*\([^)]*\)", "", row["title"]).strip()        # drop "(1999)", "(Sen to Chihiro...)"
            title = re.sub(r"^(.*), (The|A|An)$", r"\2 \1", title)      # "Matrix, The" -> "The Matrix"

            for variant in {title, title.split(":")[0]}:                 # "Star Wars: Episode IV" -> "Star Wars"
                key = _title_key(variant)

                if any(len(w) >= 4 and w not in _STOPWORDS for w in key.split()):
                    titles.add(key)

    return titles


# A single-word title ("Skyfall", but also "Windows", "Tomorrow") only counts with movie context.
_MOVIE_CONTEXT = re.compile(
    r"\b(?:worth|watch\w*|seen|villain|hero|plot|ending|cast|actors?|actress|starring|director|"
    r"directed|sequel|prequel|rated|rating|scary|trailer|spoilers?|scenes?|remake|like|similar)\b", re.I)


DEFAULT_TITLES_CSV = Path(__file__).resolve().parents[2] / "data" / "raw" / "movies.csv"


class RelevanceGuardrail(ModelGuardrail):
    def __init__(self,
                 scorer,
                 titles: Optional[set] = None,
                 block_threshold: Optional[float] = 0.6,
                 warn_threshold: float = 0.4):

        # Measured on relevance_test_100.csv: at 0.6 it blocks ~40% of off-topic messages early
        # and wrongly refuses ~2% of movie requests. 0.4-0.6 = WARN, the LLM check decides.
        super().__init__(scorer, block_threshold, warn_threshold)
        self.titles = titles if titles is not None else load_movie_titles(DEFAULT_TITLES_CSV)
        self._max_title_words = max((len(t.split()) for t in self.titles), default=0)

    def _mentions_title(self, clean: str) -> bool:

        words = _title_key(clean).split()
        for n in range(1, min(self._max_title_words, len(words)) + 1):

            for i in range(len(words) - n + 1):

                candidate = " ".join(words[i:i + n])
                if candidate not in self.titles:
                    continue

                real_words = [w for w in candidate.split() if w not in _STOPWORDS]
                if len(real_words) >= 2 or _MOVIE_CONTEXT.search(clean):
                    return True

        return False

    def apply_rules(self, clean: str) -> Optional[GuardrailResult]:

        if _SMALL_TALK.match(clean):
            return GuardrailResult(Decision.ALLOW, "rule:small_talk")

        # Very short messages ("not that one", "shorter please", "perfect, thanks") are usually
        # follow-ups that only make sense with the chat history, which this check cannot see.
        # Let them through; the LLM check sees the history and decides.

        if len(_words(clean)) <= 2 and len(clean.split()) <= 4:
            return GuardrailResult(Decision.ALLOW, "rule:short_follow_up")

        if _MOVIE_WORD.search(clean):
            return GuardrailResult(Decision.ALLOW, "rule:movie_word")

        if self.titles and self._mentions_title(clean):
            return GuardrailResult(Decision.ALLOW, "rule:movie_title")

        return None