"""Binary classifier: does this text describe an adverse drug event?

The baseline is TF-IDF + logistic regression: strong on short medical text, trains
in seconds, and its coefficients are explainable to a safety physician. The decision
threshold is tuned for recall, because a missed ADE is a compliance failure while a
false alarm only costs a reviewer a minute.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pvsentinel.config import ModelConfig
from pvsentinel.evaluation.metrics import threshold_for_recall


class ADEClassifier(Protocol):
    threshold: float

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfADEClassifier:
    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.threshold = 0.5
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(
                    lowercase=True,
                    ngram_range=self.config.tfidf_ngram_range,
                    max_features=self.config.tfidf_max_features,
                    sublinear_tf=True,
                    min_df=1,
                )),
                ("clf", LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=self.config.random_state,
                )),
            ]
        )

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfADEClassifier":
        self.pipeline.fit(list(texts), list(labels))
        return self

    def calibrate_threshold(self, texts: Sequence[str], labels: Sequence[int]) -> float:
        """Pick the highest threshold that still meets the recall target on held-out data."""
        self.threshold = threshold_for_recall(
            np.asarray(labels), self.predict_proba(texts), self.config.target_recall
        )
        return self.threshold

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))[:, 1]

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return (self.predict_proba(texts) >= self.threshold).astype(int)

    def top_features(self, n: int = 20) -> dict[str, list[tuple[str, float]]]:
        """Most indicative n-grams for each class: useful for model review with clinicians."""
        vocab = np.array(self.pipeline.named_steps["tfidf"].get_feature_names_out())
        coefs = self.pipeline.named_steps["clf"].coef_.ravel()
        order = np.argsort(coefs)
        return {
            "ade": [(vocab[i], round(float(coefs[i]), 3)) for i in order[::-1][:n]],
            "no_ade": [(vocab[i], round(float(coefs[i]), 3)) for i in order[:n]],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "threshold": self.threshold, "config": self.config}, path)

    @classmethod
    def load(cls, path: Path) -> "TfidfADEClassifier":
        state = joblib.load(path)
        model = cls(state["config"])
        model.pipeline = state["pipeline"]
        model.threshold = state["threshold"]
        return model
