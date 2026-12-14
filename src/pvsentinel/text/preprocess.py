"""Text normalisation, sentence splitting and NegEx-style negation detection."""

from __future__ import annotations

import re

_WHITESPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Simplified NegEx triggers (Chapman et al., 2001). A trigger negates entities that
# follow it within the same clause, up to NEGATION_WINDOW tokens.
NEGATION_TRIGGERS = (
    "no", "not", "denies", "denied", "without", "never", "negative for",
    "no evidence of", "no signs of", "free of", "did not experience",
    "didn't have", "did not have", "ruled out",
)
CLAUSE_BREAKERS = (" but ", " however ", " although ", " except ", ";", ",")
NEGATION_WINDOW = 6

_TRIGGER_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(NEGATION_TRIGGERS, key=len, reverse=True)) + r")\b"
)


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace while keeping character offsets meaningful."""
    return _WHITESPACE.sub(" ", text).strip().lower()


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s]


def is_negated(text: str, start: int) -> bool:
    """Return True if a negation trigger governs the span starting at ``start``.

    Looks back from the entity to the start of its clause; a trigger counts only if
    it sits within NEGATION_WINDOW tokens of the entity.
    """
    lowered = text.lower()
    sentence_start = max(lowered.rfind(c, 0, start) for c in ".!?\n") + 1
    window = lowered[sentence_start:start]

    clause_start = max((window.rfind(b) + len(b) for b in CLAUSE_BREAKERS if b in window), default=0)
    clause = window[clause_start:]

    for match in _TRIGGER_RE.finditer(clause):
        tokens_between = len(clause[match.end():].split())
        if tokens_between <= NEGATION_WINDOW:
            return True
    return False
