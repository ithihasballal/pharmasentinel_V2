"""Case summaries for human reviewers, from Claude, a local LLM (Ollama) or a template.

Summaries are only written for cases a human will review anyway. They are advisory:
they never change the seriousness or priority set by the deterministic pipeline.

Backends, chosen by ``PVS_LLM_PROVIDER`` (see ``config.LLMConfig``):

* ``AnthropicSummarizer``: Claude API. Needs ``pip install -e ".[llm]"`` and an API key.
* ``OllamaSummarizer``: open-source model on your own machine, fully offline. Needs
  Ollama running and the model pulled, e.g. ``ollama pull llama3.2:3b``.
* ``TemplateSummarizer``: no LLM. Built from the pipeline's own findings; always works.

Every LLM backend falls back to the template if the call fails or returns bad JSON,
so the API never returns an empty summary because a model was unavailable.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Protocol

from pvsentinel.config import LLMConfig
from pvsentinel.schemas import CaseSummary, TriageResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a pharmacovigilance case-processing assistant.
Extract facts ONLY from the case text. Never infer facts that are not stated.
Return a single JSON object with exactly these keys:
  "patient": short description (age/sex if stated, else null),
  "suspect_drugs": list of drug names as written in the text,
  "reactions": list of adverse reactions as written in the text,
  "onset": time to onset if stated, else null,
  "outcome": one of "recovered", "ongoing", "fatal", "unknown",
  "summary": one neutral sentence for a safety reviewer.
Output JSON only, no other text."""


class Summarizer(Protocol):
    name: str

    def summarize(self, text: str, result: TriageResult) -> CaseSummary | None: ...


# --------------------------------------------------------------------------- template
class TemplateSummarizer:
    """Deterministic summary from extracted entities. No model, no network."""

    name = "template"

    def summarize(self, text: str, result: TriageResult) -> CaseSummary:
        drugs = _unique(e.text for e in result.drugs)
        reactions = _unique(e.preferred_term or e.text for e in result.reactions if not e.negated)
        criteria = [c.replace("_", " ") for c in result.seriousness.criteria]

        if not result.has_ade:
            sentence = "No adverse drug event detected"
            sentence += f" (mentions {', '.join(drugs)})." if drugs else "."
        else:
            sentence = (f"Suspected {', '.join(reactions) or 'adverse reaction'} "
                        f"associated with {', '.join(drugs) or 'an unidentified drug'}")
            sentence += f"; seriousness: {', '.join(criteria)}." if criteria else "; non-serious."

        return CaseSummary(
            summary=sentence,
            suspect_drugs=drugs,
            reactions=reactions,
            outcome="fatal" if "death" in result.seriousness.criteria else "unknown",
            generated_by=self.name,
        )


# --------------------------------------------------------------------------- LLM base
class _LLMSummarizer:
    name = "llm"

    def __init__(self, config: LLMConfig, fallback: TemplateSummarizer | None = None) -> None:
        self.config = config
        self.fallback = fallback or TemplateSummarizer()

    def _complete(self, text: str) -> str:
        raise NotImplementedError

    def summarize(self, text: str, result: TriageResult) -> CaseSummary:
        try:
            payload = json.loads(_strip_code_fence(self._complete(text)))
            return _validate(payload, text, generated_by=self.name)
        except Exception as exc:  # network, timeout, bad JSON: never break triage
            logger.warning("%s summary failed (%s); using template", self.name, exc)
            return self.fallback.summarize(text, result)


class AnthropicSummarizer(_LLMSummarizer):
    name = "anthropic"

    def __init__(self, config: LLMConfig, fallback: TemplateSummarizer | None = None) -> None:
        super().__init__(config, fallback)
        import anthropic  # optional dependency, imported only when this backend is chosen

        self._client = anthropic.Anthropic()

    def _complete(self, text: str) -> str:
        response = self._client.messages.create(
            model=self.config.anthropic_model,
            max_tokens=self.config.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"<case_text>\n{text}\n</case_text>"}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OllamaSummarizer(_LLMSummarizer):
    """Local model served by Ollama (https://ollama.com). Data never leaves the machine,
    which is also the realistic choice for patient data in a regulated company."""

    name = "ollama"

    # Bypass any system proxy: Ollama runs on localhost.
    _opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        req = urllib.request.Request(
            self.config.ollama_url.rstrip("/") + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=timeout or self.config.timeout_seconds) as resp:
            return json.loads(resp.read())

    def is_ready(self) -> bool:
        """True if Ollama is running and the configured model has been pulled."""
        try:
            names = {m["name"] for m in self._request("/api/tags", timeout=2).get("models", [])}
        except Exception:
            return False
        wanted = self.config.ollama_model
        if wanted in names or f"{wanted}:latest" in names:
            return True
        logger.warning("Ollama is running but model %r is not pulled. Run: ollama pull %s", wanted, wanted)
        return False

    def _complete(self, text: str) -> str:
        response = self._request("/api/chat", {
            "model": self.config.ollama_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"<case_text>\n{text}\n</case_text>"},
            ],
            "format": "json",            # Ollama constrains output to valid JSON
            "stream": False,
            "options": {"temperature": 0},
        })
        return response["message"]["content"]


# --------------------------------------------------------------------------- factory
def build_summarizer(config: LLMConfig | None = None) -> Summarizer | None:
    config = config or LLMConfig()
    provider = config.provider
    template = TemplateSummarizer()

    if provider == "none":
        return None
    if provider == "template":
        return template
    if provider in ("anthropic", "auto"):
        import os

        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                return AnthropicSummarizer(config, template)
            except ImportError:
                logger.warning('anthropic package missing: pip install -e ".[llm]"')
        elif provider == "anthropic":
            logger.warning("ANTHROPIC_API_KEY not set; falling back")
    if provider in ("ollama", "auto"):
        ollama = OllamaSummarizer(config, template)
        if ollama.is_ready():
            return ollama
        if provider == "ollama":
            logger.warning("Ollama not reachable at %s; using template summaries", config.ollama_url)
    return template


# --------------------------------------------------------------------------- helpers
def _validate(payload: dict, source: str, generated_by: str) -> CaseSummary:
    """Hallucination guard: keep only drugs/reactions that literally occur in the source."""
    lowered = source.lower()

    def grounded(key: str) -> list[str]:
        return [x for x in payload.get(key) or [] if isinstance(x, str) and x.strip() and x.lower() in lowered]

    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("LLM returned no summary")
    outcome = payload.get("outcome")
    return CaseSummary(
        summary=summary.strip(),
        patient=payload.get("patient") if isinstance(payload.get("patient"), str) else None,
        suspect_drugs=grounded("suspect_drugs"),
        reactions=grounded("reactions"),
        onset=payload.get("onset") if isinstance(payload.get("onset"), str) else None,
        outcome=outcome if outcome in {"recovered", "ongoing", "fatal", "unknown"} else "unknown",
        generated_by=generated_by,
    )


def _strip_code_fence(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rsplit("```", 1)[0]
    return raw.strip()


def _unique(items) -> list[str]:
    seen: dict[str, str] = {}
    for item in items:
        seen.setdefault(item.lower(), item)
    return list(seen.values())
