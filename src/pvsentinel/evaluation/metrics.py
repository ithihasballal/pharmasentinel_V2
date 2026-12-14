"""Evaluation utilities with a safety-first view of errors."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_for_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float) -> float:
    """Threshold with the best precision among those meeting ``target_recall``.

    When several thresholds tie on precision, the lowest one is taken: it buys extra
    recall (a safety margin on unseen data) at no cost in false alarms.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision/recall have one more element than thresholds; drop the final point.
    precision, recall = precision[:-1], recall[:-1]
    ok = np.where(recall >= target_recall)[0]
    if len(ok) == 0:
        return float(thresholds.min())
    best_precision = precision[ok].max()
    candidates = ok[np.isclose(precision[ok], best_precision)]
    return float(thresholds[candidates].min())


def classification_report(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_score), 4),
        "pr_auc": round(average_precision_score(y_true, y_score), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),   # missed ADEs: the number that matters most
        "true_negatives": int(tn),
        # Share of incoming volume the model can route away from full manual review.
        "auto_deprioritised_rate": round(float((y_pred == 0).mean()), 4),
    }


def entity_scores(gold: list[set[str]], predicted: list[set[str]]) -> dict[str, float]:
    """Micro precision/recall/F1 over sets of normalised entity strings per document."""
    tp = sum(len(g & p) for g, p in zip(gold, predicted))
    fp = sum(len(p - g) for g, p in zip(gold, predicted))
    fn = sum(len(g - p) for g, p in zip(gold, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
