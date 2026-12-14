"""REST API for case triage.

Development:  uvicorn pvsentinel.api.app:app --reload
Production:   python scripts/serve.py          (or: docker compose up -d)
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from pvsentinel import __version__
from pvsentinel.config import settings
from pvsentinel.schemas import CaseInput, TriageResult
from pvsentinel.triage.pipeline import TriagePipeline

logger = logging.getLogger("pvsentinel.api")
access_log = logging.getLogger("pvsentinel.access")

api_settings = settings.api
_state: dict[str, TriagePipeline] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _state["pipeline"] = TriagePipeline.from_settings()
        summarizer = _state["pipeline"].summarizer
        logger.info("model loaded; summarizer=%s", summarizer.name if summarizer else "none")
    except FileNotFoundError as exc:
        _state.clear()  # /health returns 503 until a model has been trained
        logger.error("model not loaded: %s", exc)
    if not api_settings.api_key:
        logger.warning("PVS_API_KEY is not set: /triage endpoints are open to anyone who can reach them")
    yield
    _state.clear()


app = FastAPI(
    title="PharmaSentinel",
    description="AI-assisted adverse drug event detection and case triage.",
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One line per request: method, path, status, duration. Never the report text,
    which may contain patient information."""
    start = time.perf_counter()
    response = await call_next(request)
    access_log.info(
        "%s %s %d %.0fms", request.method, request.url.path, response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(_api_key_header)) -> None:
    """Checks X-API-Key when PVS_API_KEY is configured; open otherwise (local demos)."""
    expected = api_settings.api_key
    if expected and not (key and secrets.compare_digest(key, expected)):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")


def _pipeline() -> TriagePipeline:
    if "pipeline" not in _state:
        raise HTTPException(503, "Model not loaded. Run `python scripts/train.py` first.")
    return _state["pipeline"]


@app.get("/health")
def health() -> JSONResponse:
    """200 when ready to serve; 503 when the model is missing (Docker restarts or flags it)."""
    pipeline = _state.get("pipeline")
    body = {
        "status": "ok" if pipeline else "unavailable",
        "model_loaded": pipeline is not None,
        "summarizer": pipeline.summarizer.name if pipeline and pipeline.summarizer else None,
        "auth_required": bool(api_settings.api_key),
        "version": __version__,
    }
    return JSONResponse(body, status_code=200 if pipeline else 503)


@app.post("/triage", response_model=TriageResult, dependencies=[Depends(require_api_key)])
def triage(case: CaseInput) -> TriageResult:
    return _pipeline().run(case)


@app.post("/triage/batch", response_model=list[TriageResult], dependencies=[Depends(require_api_key)])
def triage_batch(cases: list[CaseInput]) -> list[TriageResult]:
    if len(cases) > api_settings.max_batch:
        raise HTTPException(413, f"Batch limit is {api_settings.max_batch} cases.")
    results = _pipeline().run_batch(cases)
    # Return the work queue in the order a safety team should work it.
    return sorted(results, key=lambda r: (r.priority.value, -r.ade_probability))
