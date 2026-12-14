"""Summarizer tests. A tiny fake Ollama server exercises the real HTTP code path,
so these tests run anywhere, with or without Ollama installed."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pvsentinel.config import LLMConfig
from pvsentinel.models.summarizer import (
    OllamaSummarizer,
    TemplateSummarizer,
    _strip_code_fence,
    build_summarizer,
)
from pvsentinel.schemas import CaseInput

CASE = "Patient on warfarin presented with GI bleeding and died."


class _FakeOllama(BaseHTTPRequestHandler):
    reply: dict = {}

    def do_GET(self):  # /api/tags
        self._send({"models": [{"name": "llama3.2:3b"}]})

    def do_POST(self):  # /api/chat
        self.rfile.read(int(self.headers["Content-Length"]))
        self._send({"message": {"role": "assistant", "content": json.dumps(self.reply)}})

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_ollama():
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _config(url: str, **kw) -> LLMConfig:
    return replace(LLMConfig(), provider="ollama", ollama_url=url, **kw)


def test_template_summary(pipeline):
    result = pipeline.run(CaseInput(case_id="1", text=CASE))
    s = TemplateSummarizer().summarize(CASE, result)
    assert s.generated_by == "template"
    assert "warfarin" in s.summary and "death" in s.summary
    assert s.outcome == "fatal"


def test_ollama_summary_and_hallucination_guard(pipeline, fake_ollama):
    _FakeOllama.reply = {
        "patient": None,
        "suspect_drugs": ["warfarin", "aspirin"],      # aspirin is NOT in the text
        "reactions": ["GI bleeding"],
        "onset": None,
        "outcome": "fatal",
        "summary": "Fatal GI bleeding in a patient on warfarin.",
    }
    summarizer = OllamaSummarizer(_config(fake_ollama))
    assert summarizer.is_ready()

    result = pipeline.run(CaseInput(case_id="1", text=CASE))
    s = summarizer.summarize(CASE, result)
    assert s.generated_by == "ollama"
    assert s.suspect_drugs == ["warfarin"]           # hallucinated drug dropped
    assert s.outcome == "fatal"


def test_bad_llm_output_falls_back_to_template(pipeline, fake_ollama):
    _FakeOllama.reply = {"summary": ""}              # unusable answer
    result = pipeline.run(CaseInput(case_id="1", text=CASE))
    s = OllamaSummarizer(_config(fake_ollama)).summarize(CASE, result)
    assert s.generated_by == "template"


def test_missing_model_is_not_ready(fake_ollama):
    assert not OllamaSummarizer(_config(fake_ollama, ollama_model="mistral")).is_ready()


def test_factory_falls_back_when_nothing_available(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = replace(LLMConfig(), provider="auto", ollama_url="http://127.0.0.1:9")  # nothing listens
    assert build_summarizer(cfg).name == "template"
    assert build_summarizer(replace(cfg, provider="none")) is None


def test_factory_picks_ollama_when_running(monkeypatch, fake_ollama):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = replace(LLMConfig(), provider="auto", ollama_url=fake_ollama)
    assert build_summarizer(cfg).name == "ollama"


def test_strip_code_fence():
    assert _strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'


def test_pipeline_attaches_summary_only_for_review_cases(classifier, extractor):
    from pvsentinel.triage.pipeline import TriagePipeline

    p = TriagePipeline(classifier, extractor, summarizer=TemplateSummarizer())
    serious = p.run(CaseInput(case_id="a", text=CASE))
    routine = p.run(CaseInput(case_id="b", text="Asked whether metformin can be taken with food."))
    assert serious.case_summary is not None
    assert routine.needs_human_review or routine.case_summary is None
