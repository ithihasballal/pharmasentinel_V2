"""Central configuration. Every tunable lives here so experiments are reproducible."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Where lexicons/ and artifacts/ live. Defaults to the source checkout; a container
# installs the package into site-packages, so it sets PVS_HOME=/app instead.
PROJECT_ROOT = Path(os.getenv("PVS_HOME") or Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    lexicons: Path = PROJECT_ROOT / "lexicons"
    data: Path = PROJECT_ROOT / "data"
    artifacts: Path = PROJECT_ROOT / "artifacts"

    @property
    def drug_lexicon(self) -> Path:
        return self.lexicons / "drugs.txt"

    @property
    def reaction_lexicon(self) -> Path:
        return self.lexicons / "reactions.csv"

    @property
    def classifier(self) -> Path:
        return self.artifacts / "ade_classifier.joblib"


@dataclass(frozen=True)
class ModelConfig:
    random_state: int = 42
    test_size: float = 0.2
    # Pharmacovigilance cares more about missing an ADE than about a false alarm,
    # so we choose the decision threshold that keeps recall at or above this target.
    target_recall: float = 0.95
    tfidf_max_features: int = 50_000
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    term_match_min_score: float = 0.55


@dataclass(frozen=True)
class LLMConfig:
    """Which summarizer to use for cases sent to human review.

    PVS_LLM_PROVIDER:
      auto      (default) Claude if ANTHROPIC_API_KEY is set, else a local Ollama model
                if one is running, else the built-in template summary.
      anthropic Claude API (needs ANTHROPIC_API_KEY).
      ollama    Local open-source LLM, fully offline (needs Ollama running).
      template  Deterministic summary built from the pipeline's own findings. No LLM.
      none      No summaries.
    """

    provider: str = field(default_factory=lambda: os.getenv("PVS_LLM_PROVIDER", "auto").lower())
    anthropic_model: str = field(default_factory=lambda: os.getenv("PVS_ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    ollama_model: str = field(default_factory=lambda: os.getenv("PVS_OLLAMA_MODEL", "llama3.2:3b"))
    ollama_url: str = field(default_factory=lambda: os.getenv("PVS_OLLAMA_URL", "http://localhost:11434"))
    max_tokens: int = 1024
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class APIConfig:
    """Production API settings, read from the environment (see .env.example)."""

    # When set, /triage endpoints require the header  X-API-Key: <value>.
    api_key: str = field(default_factory=lambda: os.getenv("PVS_API_KEY", ""))
    max_batch: int = field(default_factory=lambda: int(os.getenv("PVS_MAX_BATCH", "500")))


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    model: ModelConfig = field(default_factory=ModelConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    api: APIConfig = field(default_factory=APIConfig)


settings = Settings()
