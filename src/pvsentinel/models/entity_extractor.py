"""Drug and reaction extraction.

Baseline: dictionary matching with negation detection. It is transparent, fast and
gives auditors an exact span for every finding. ``ner_transformer.py`` provides a
fine-tunable model behind the same interface for higher recall on unseen terms.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Protocol

from pvsentinel.models.term_coder import TermCoder
from pvsentinel.schemas import Entity
from pvsentinel.text.preprocess import is_negated


class EntityExtractor(Protocol):
    def extract(self, text: str) -> list[Entity]: ...


def load_wordlist(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip().lower() for ln in lines if ln.strip() and not ln.startswith("#")]


def _compile(terms: Iterable[str]) -> re.Pattern[str]:
    # Longest first, so "anaphylactic shock" wins over "shock".
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in ordered) + r")\b", re.IGNORECASE)


class LexiconEntityExtractor:
    def __init__(self, drugs: Iterable[str], coder: TermCoder) -> None:
        self.coder = coder
        self._drug_re = _compile(drugs)
        self._reaction_re = _compile(coder.terms)

    def extract(self, text: str) -> list[Entity]:
        entities: list[Entity] = []
        for m in self._drug_re.finditer(text):
            entities.append(Entity(text=m.group(0), label="DRUG", start=m.start(), end=m.end()))

        for m in self._reaction_re.finditer(text):
            coded = self.coder.code(m.group(0))
            entities.append(
                Entity(
                    text=m.group(0),
                    label="REACTION",
                    start=m.start(),
                    end=m.end(),
                    negated=is_negated(text, m.start()),
                    preferred_term=coded.preferred_term if coded else None,
                    system_organ_class=coded.system_organ_class if coded else None,
                    match_score=coded.score if coded else None,
                )
            )
        return sorted(entities, key=lambda e: e.start)
