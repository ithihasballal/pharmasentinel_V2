"""Train the ADE classifier and tune its threshold for the recall target.

Examples:
    python scripts/train.py --data synthetic          # offline smoke run
    python scripts/train.py --data ade_corpus         # real benchmark (downloads ~5 MB)
    python scripts/train.py --data csv --csv my.csv   # your own labelled data
"""

from __future__ import annotations

import argparse
import json

from sklearn.model_selection import train_test_split

from pvsentinel.config import settings
from pvsentinel.data import loaders, synthetic
from pvsentinel.evaluation.metrics import classification_report
from pvsentinel.models.ade_classifier import TfidfADEClassifier


def load(source: str, csv_path: str | None):
    if source == "synthetic":
        return synthetic.generate()
    if source == "ade_corpus":
        return loaders.load_ade_corpus_v2()
    if source == "csv":
        if not csv_path:
            raise SystemExit("--csv is required with --data csv")
        return loaders.load_csv(csv_path)
    raise SystemExit(f"Unknown data source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "ade_corpus", "csv"], default="synthetic")
    parser.add_argument("--csv")
    args = parser.parse_args()

    cfg = settings.model
    df = load(args.data, args.csv)
    print(f"Loaded {len(df):,} examples ({df['label'].mean():.1%} ADE)")

    # train / calibration / test = 64 / 16 / 20, stratified
    train_df, test_df = train_test_split(df, test_size=cfg.test_size, stratify=df["label"],
                                         random_state=cfg.random_state)
    fit_df, cal_df = train_test_split(train_df, test_size=0.2, stratify=train_df["label"],
                                      random_state=cfg.random_state)

    model = TfidfADEClassifier(cfg).fit(fit_df["text"], fit_df["label"])
    threshold = model.calibrate_threshold(cal_df["text"], cal_df["label"])
    print(f"Threshold for recall >= {cfg.target_recall}: {threshold:.3f}")

    report = classification_report(test_df["label"].to_numpy(), model.predict_proba(test_df["text"]), threshold)
    print("Held-out test metrics:\n" + json.dumps(report, indent=2))

    model.save(settings.paths.classifier)
    out = settings.paths.artifacts / "metrics.json"
    out.write_text(json.dumps({"data": args.data, **report}, indent=2))
    print(f"Saved model to {settings.paths.classifier} and metrics to {out}")


if __name__ == "__main__":
    main()
