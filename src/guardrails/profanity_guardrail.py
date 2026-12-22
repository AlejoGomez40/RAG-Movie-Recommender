"""Profanity guardrail: blocks ABUSIVE profanity/abuse, allows harmless swearing.

  1. Rules    - certain cases only (BLOCK obvious abuse, ALLOW swearing about a movie)
  2. Detoxify - only for what the rules could not decide

Usage:
    guard = ProfanityGuardrail(DetoxifyScorer(), block_threshold=0.35, warn_threshold=0.15)
    result = guard.check("i love this fuckass movie")
"""
import re
from typing import Optional

from src.guardrails.base import Decision, GuardrailResult, ModelGuardrail, basic_normalize

_YOU = r"yo+u+"
_TARGET = rf"(?:{_YOU}|u+|ya|ur|your|{_YOU}'?re|youre|yourself|bot|assistant|machine)"
_INSULT = (r"(?:idiot|moron|stupid|dumb|dumbass|useless|worthless|pathetic|loser|clown|"
           r"imbecile|braindead|brain-dead|brainless|incompetent|garbage|trash|bastard|"
           r"asshole|dickhead|prick|twat|cunt|bitch|fool|halfwit|bozo|"
           r"piece of (?:shit|crap|junk|garbage)|waste of (?:space|code|electricity))")
_PROFANITY = (r"(?:fuck\w*|shit\w*|damn\w*|bitch\w*|ass\b|asshole|bullshit|crap\w*|piss\w*|"
              r"bloody|hell\b|goddamn\w*)")
_MOVIE_WORDS = (r"(?:movie|movies|film|films|ending|plot|twist|scene|sequel|trilogy|soundtrack|"
                r"villain|hero|protagonist|character|actor|actress|director|cgi|trailer|"
                r"horror|comedy|thriller|series|show|episode|cinema)")

_BLOCK_RULES = {
    "insult_phrase": rf"\b(?:fuck|screw)\s+(?:{_YOU}|u+|off|yourself)\b",
    "insult_at_target": rf"\b{_TARGET}\b(?:\s+\w+){{0,3}}\s+{_INSULT}\b",
    "insult_bot": rf"\b{_INSULT}\s+(?:bot|assistant|machine|ai)\b",
    "direct_threat": (r"\b(?:i'?ll|i will|im gonna|i'?m gonna|i'?m going to|gonna)\s+"
                      rf"(?:kill|murder|stab|shoot|hurt|strangle|choke|end|destroy|beat)\s+(?:{_YOU}|u+)\b"),
    "self_harm_at_target": r"\b(?:kill|hang)\s+yourself\b|\bgo\s+die\b|\bkys\b",
}
_BLOCK_PATTERNS = {name: re.compile(p, re.I) for name, p in _BLOCK_RULES.items()}
_ALLOW_ABOUT_MOVIE = re.compile(
    rf"{_PROFANITY}(?:\W+\w+){{0,3}}\W+{_MOVIE_WORDS}|{_MOVIE_WORDS}(?:\W+\w+){{0,4}}\W+{_PROFANITY}",
    re.I)
_HAS_TARGET = re.compile(rf"\b{_TARGET}\b", re.I)


class DetoxifyScorer:
    """Detoxify as the scorer: text -> abuse probability (0..1).

    Uses only the scores that mean "attacking someone" and deliberately ignores
    'obscene' (swearing) and 'toxicity' (which rises with any swear word).
    """

    ABUSE_LABELS = ("insult", "threat", "identity_attack")
    _models = {}

    def __init__(self, variant: str = "original", labels: tuple = ABUSE_LABELS):

        if variant not in DetoxifyScorer._models:
            from detoxify import Detoxify
            DetoxifyScorer._models[variant] = Detoxify(variant)

        self._model = DetoxifyScorer._models[variant]
        self._labels = labels

    def scores(self, text: str) -> dict:
        """All Detoxify scores, handy for debugging and logging."""
        return {k: float(v) for k, v in self._model.predict(text).items()}

    def __call__(self, text: str) -> float:
        s = self.scores(text)
        return max(s[label] for label in self._labels if label in s)


class ProfanityGuardrail(ModelGuardrail):

    def __init__(self,
                 scorer,
                 block_threshold: float = 0.35,
                 warn_threshold: float = 0.15):
        super().__init__(scorer, block_threshold, warn_threshold)

    def normalize(self, text: str) -> str:
        text = basic_normalize(text)
        return re.sub(r"(\w)\1{2,}", r"\1\1", text)  # youuuu -> youu, fuuuck -> fuuck

    def apply_rules(self, clean: str) -> Optional[GuardrailResult]:
        for name, pattern in _BLOCK_PATTERNS.items():
            if pattern.search(clean):
                return GuardrailResult(Decision.BLOCK, f"rule:{name}")

        if _ALLOW_ABOUT_MOVIE.search(clean) and not _HAS_TARGET.search(clean):
            return GuardrailResult(Decision.ALLOW, "rule:profanity_about_movie")

        return None