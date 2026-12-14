"""Read evaluation outputs so the ROI model uses measured, not assumed, model numbers."""

from __future__ import annotations

import json

from pvsentinel.config import settings


def load_auto_deprioritised_rate(default: float) -> float:
    """Measured share of cases the model de-prioritises, if trained on real data.

    Synthetic-data metrics are ignored: they are far too optimistic to price anything.
    """
    path = settings.paths.artifacts / "metrics.json"
    if not path.exists():
        return default
    metrics = json.loads(path.read_text())
    if metrics.get("data") == "synthetic":
        return default
    return float(metrics.get("auto_deprioritised_rate", default))
