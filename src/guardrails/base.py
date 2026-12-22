"""Shared building blocks for model-backed guardrails.

Every guardrail runs the same three steps (template method):
  1. normalize(text)    - clean up spelling tricks
  2. apply_rules(text)  - certain cases only; return None when unsure
  3. scorer(text)       - a model probability for everything the rules left open
"""

import unicodedata
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class Decision(Enum):
    ALLOW = "allow"
    WARN = "warn"
    BLOCK = "block"


@dataclass(frozen=True)
class GuardrailResult:
    decision: Decision
    reason: str
    score: Optional[float] = None


_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")


def basic_normalize(text: str) -> str:
    """Unicode look-alikes -> plain letters, drop invisible characters, curly quotes -> straight."""

    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("’", "'").replace("‘", "'")

    return re.sub(r"\s+", " ", text).strip()


class ModelGuardrail(ABC):
    def __init__(self,
                 scorer: Callable[[str], float],
                 block_threshold: Optional[float],
                 warn_threshold: float):

        """block_threshold=None: the model may only WARN, never BLOCK (only rules block)."""

        upper = 1 if block_threshold is None else block_threshold
        if not 0 <= warn_threshold <= upper <= 1:
            raise ValueError("need 0 <= warn_threshold <= block_threshold <= 1")

        self.scorer = scorer
        self.block_threshold = block_threshold
        self.warn_threshold = warn_threshold

    def normalize(self, text: str) -> str:
        return basic_normalize(text)

    @abstractmethod
    def apply_rules(self, clean: str) -> Optional[GuardrailResult]:
        """Return a result only when certain; None hands the text to the model."""

    def check(self, text: str) -> GuardrailResult:

        clean = self.normalize(text)
        ruled = self.apply_rules(clean)

        if ruled is not None:
            return ruled

        score = self.scorer(clean)

        if self.block_threshold is not None and score >= self.block_threshold:
            return GuardrailResult(Decision.BLOCK, "model", score)

        if score >= self.warn_threshold:
            return GuardrailResult(Decision.WARN, "model", score)

        return GuardrailResult(Decision.ALLOW, "model", score)