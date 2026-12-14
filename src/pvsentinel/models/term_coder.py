"""Normalise free-text reaction mentions to a controlled vocabulary.

Production systems code to MedDRA Preferred Terms (licensed). This module uses an
open, illustrative lexicon with the same shape (term -> preferred term -> system
organ class) so a MedDRA file can be dropped in without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass(frozen=True)
class CodedTerm:
    verbatim: str
    preferred_term: str
    system_organ_class: str
    score: float


class TermCoder:
    """Character n-gram similarity search: robust to typos and plural/spelling variants."""

    def __init__(self, lexicon: pd.DataFrame, min_score: float = 0.55) -> None:
        required = {"term", "preferred_term", "soc"}
        if not required.issubset(lexicon.columns):
            raise ValueError(f"Lexicon needs columns {required}")
        self.lexicon = lexicon.assign(term=lexicon["term"].str.lower().str.strip()).reset_index(drop=True)
        self.min_score = min_score
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self._matrix = self._vectorizer.fit_transform(self.lexicon["term"])

    @classmethod
    def from_csv(cls, path: Path, min_score: float = 0.55) -> "TermCoder":
        return cls(pd.read_csv(path), min_score=min_score)

    @property
    def terms(self) -> list[str]:
        return self.lexicon["term"].tolist()

    def code(self, verbatim: str) -> CodedTerm | None:
        query = verbatim.lower().strip()
        if not query:
            return None
        scores = linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()
        best = int(scores.argmax())
        if scores[best] < self.min_score:
            return None
        row = self.lexicon.iloc[best]
        return CodedTerm(verbatim, row["preferred_term"], row["soc"], round(float(scores[best]), 3))
