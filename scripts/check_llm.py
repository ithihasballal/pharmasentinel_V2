"""Check which summarizer will be used on this machine and try it on one case.

    python scripts/check_llm.py
    PVS_LLM_PROVIDER=ollama PVS_OLLAMA_MODEL=qwen2.5:7b python scripts/check_llm.py
"""

from __future__ import annotations

import logging
import time

from pvsentinel.config import settings
from pvsentinel.models.summarizer import build_summarizer
from pvsentinel.schemas import CaseInput
from pvsentinel.triage.pipeline import TriagePipeline

CASE = CaseInput(
    case_id="CHECK-1",
    text="A 67-year-old man on warfarin was admitted to hospital with GI bleeding two weeks "
         "after starting ciprofloxacin. He recovered after a transfusion.",
)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = settings.llm
    print(f"PVS_LLM_PROVIDER = {cfg.provider}")
    print(f"Ollama URL/model = {cfg.ollama_url} / {cfg.ollama_model}")

    summarizer = build_summarizer(cfg)
    print(f"Summarizer in use: {summarizer.name if summarizer else 'none'}\n")

    pipeline = TriagePipeline.from_settings()
    start = time.perf_counter()
    result = pipeline.run(CASE)
    elapsed = time.perf_counter() - start

    print(f"Priority: {result.priority.value}   review: {result.review_reasons}")
    if result.case_summary:
        print(result.case_summary.model_dump_json(indent=2))
    print(f"\nTook {elapsed:.1f}s (a local LLM's first call also loads the model; later calls are faster)")


if __name__ == "__main__":
    main()
