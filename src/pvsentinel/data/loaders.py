"""Dataset loaders. Every loader returns a DataFrame with columns ``text`` and ``label``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ADE_CORPUS_HF_ID = "ade-benchmark-corpus/ade_corpus_v2"


def load_ade_corpus_v2() -> pd.DataFrame:
    """ADE Corpus V2 (Gurulingappa et al., 2012): ~23.5k sentences from PubMed case
    reports labelled ADE-related (1) or not (0). Public on the Hugging Face Hub.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('pip install -e ".[transformers]" to download ADE Corpus V2') from exc

    ds = load_dataset(ADE_CORPUS_HF_ID, "Ade_corpus_v2_classification", split="train")
    df = ds.to_pandas()[["text", "label"]]
    return _clean(df)


def load_csv(path: Path, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={text_col: "text", label_col: "label"})
    return _clean(df[["text", "label"]])


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    # Corpus contains exact duplicates; dropping them prevents train/test leakage.
    return df[df["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)
