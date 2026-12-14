"""Production server: checks the setup, then runs the API with several worker processes.

    python scripts/serve.py              # Windows, macOS or Linux
    docker compose up -d                 # the same command runs inside the container

Settings come from environment variables (see .env.example):
    HOST, PORT, WEB_CONCURRENCY (worker processes), LOG_LEVEL, plus the PVS_* settings.

Unlike `uvicorn --reload` (development), this runs without auto-reload, with several
workers so one slow request does not block the others, and refuses to start if the
trained model is missing.
"""

from __future__ import annotations

import os
import sys

import uvicorn

from pvsentinel import __version__
from pvsentinel.config import settings


def log_config(level: str) -> dict:
    """Timestamped, one-line logs for our loggers and uvicorn's; applied in every worker."""
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"default": {"format": fmt, "datefmt": "%Y-%m-%dT%H:%M:%S%z"}},
        "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "default",
                                 "stream": "ext://sys.stdout"}},
        "loggers": {
            "pvsentinel": {"handlers": ["console"], "level": level, "propagate": False},
            "uvicorn": {"handlers": ["console"], "level": level, "propagate": False},
            "uvicorn.error": {"level": level},
        },
    }


def preflight() -> None:
    """Fail fast with a clear message instead of starting a server that cannot work."""
    problems = []
    if not settings.paths.classifier.exists():
        problems.append(f"model not found at {settings.paths.classifier} "
                        "(run: python scripts/train.py --data synthetic)")
    for path in (settings.paths.drug_lexicon, settings.paths.reaction_lexicon):
        if not path.exists():
            problems.append(f"lexicon not found at {path}")
    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    preflight()
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT") or os.getenv("API_PORT") or "8000")
    workers = int(os.getenv("WEB_CONCURRENCY", "2"))
    level = os.getenv("LOG_LEVEL", "info").upper()

    print(f"PharmaSentinel {__version__}: {workers} worker(s) on http://{host}:{port}  "
          f"(LLM provider: {settings.llm.provider}, auth: {'on' if settings.api.api_key else 'OFF'})",
          flush=True)
    uvicorn.run(
        "pvsentinel.api.app:app",
        host=host,
        port=port,
        workers=workers,
        log_config=log_config(level),
        access_log=False,          # our middleware logs each request, without report text
        proxy_headers=True,        # correct client IPs behind a reverse proxy
        timeout_keep_alive=5,
    )


if __name__ == "__main__":
    main()
