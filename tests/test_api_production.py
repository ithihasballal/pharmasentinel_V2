"""Production behaviour of the API: auth, health status codes and input limits."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from pvsentinel.api import app as api_module

CASE = {"case_id": "x", "text": "Rash after amoxicillin."}


@pytest.fixture
def client(pipeline, monkeypatch):
    def make(api_key: str = "", max_batch: int = 500, loaded: bool = True):
        monkeypatch.setattr(api_module, "api_settings",
                            replace(api_module.api_settings, api_key=api_key, max_batch=max_batch))
        c = TestClient(api_module.app)
        c.__enter__()
        api_module._state.clear()
        if loaded:
            api_module._state["pipeline"] = pipeline
        return c
    return make


def test_health_is_503_without_a_model(client):
    r = client(loaded=False).get("/health")
    assert r.status_code == 503 and r.json()["model_loaded"] is False


def test_api_key_required_when_configured(client):
    c = client(api_key="s3cret")
    assert c.get("/health").status_code == 200                      # health stays open
    assert c.post("/triage", json=CASE).status_code == 401
    assert c.post("/triage", json=CASE, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/triage", json=CASE, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_open_when_no_key_configured(client):
    assert client().post("/triage", json=CASE).status_code == 200


def test_text_length_limit(client):
    assert client().post("/triage", json={"case_id": "x", "text": "a" * 20_001}).status_code == 422


def test_batch_limit_is_configurable(client):
    r = client(max_batch=2).post("/triage/batch", json=[CASE, CASE, CASE])
    assert r.status_code == 413
