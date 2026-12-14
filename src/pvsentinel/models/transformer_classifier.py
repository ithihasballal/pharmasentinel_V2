"""Fine-tuned biomedical transformer for ADE classification (optional upgrade).

Requires: pip install -e ".[transformers]"  (torch, transformers, datasets)
A GPU helps but a few epochs on ADE Corpus V2 (~23k sentences) fit on a free Colab T4.

Implements the same ``predict_proba`` / ``threshold`` interface as the TF-IDF
baseline, so the triage pipeline can swap models without code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


class TransformerADEClassifier:
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, max_length: int = 128) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError('Install extras: pip install -e ".[transformers]"') from exc

        self._torch = torch
        self.checkpoint = checkpoint
        self.max_length = max_length
        self.threshold = 0.5
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2).to(self.device)

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        output_dir: Path,
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
    ) -> "TransformerADEClassifier":
        from datasets import Dataset
        from transformers import Trainer, TrainingArguments

        ds = Dataset.from_dict({"text": list(texts), "label": list(labels)})
        ds = ds.map(
            lambda b: self.tokenizer(b["text"], truncation=True, max_length=self.max_length, padding="max_length"),
            batched=True,
        )
        args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=50,
            save_strategy="no",
            report_to=[],
        )
        Trainer(model=self.model, args=args, train_dataset=ds).train()
        return self

    def predict_proba(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        self.model.eval()
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(
                    list(texts[i:i + batch_size]), truncation=True, max_length=self.max_length,
                    padding=True, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs) if probs else np.array([])

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "threshold.txt").write_text(str(self.threshold))
