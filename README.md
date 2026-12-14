# PharmaSentinel: AI-Assisted Adverse Drug Event Detection & Case Triage

An end-to-end NLP system that reads unstructured safety reports (call-center notes,
emails, social media posts, literature abstracts) and turns them into a prioritized,
auditable pharmacovigilance work queue.

```
free text ─► ADE classifier ─► drug & reaction extraction ─► term coding ─► seriousness (ICH E2A)
                 │                    (+ negation)               (MedDRA-style)        │
                 └──────────────── priority + reporting clock + human-review routing ◄─┘
                                              │
                  reviewer summary: Claude  |  local LLM via Ollama  |  template
                                              │
                                     FastAPI  /triage  /triage/batch
```

---

## 1. The problem

Every pharmaceutical company must collect, assess and report adverse events for its
products. Regulators set hard deadlines. Under ICH E2A and FDA/EMA rules, serious
unexpected reactions must be reported within **15 calendar days**. Fatal or
life-threatening reactions in clinical trials (SUSARs) have a **7-day** deadline.

The bottleneck is **case intake**. Reports arrive as messy free text from many
channels, and human safety associates must:

1. decide whether the text describes an adverse event at all (most inbound text does not)
2. pull out the suspect drug and the reactions
3. code reactions to a controlled vocabulary (MedDRA)
4. judge seriousness, which sets the regulatory clock
5. queue the case for a medical reviewer

This work is manual, repetitive and grows with every product launch and new social
channel. A missed or late serious case is a compliance finding. That is why case
processing automation is one of the most active AI investment areas in pharma
safety today.

**What this project does:** it automates steps 1–5 as *decision support*. Humans stay
in the loop for every serious or uncertain case. The system removes the low-value
reading and makes sure the most urgent cases are worked first.

## 2. Design principles (why it is built this way)

| Principle | Implementation |
|---|---|
| **Recall over precision.** A missed ADE costs far more than a false alarm. | The decision threshold is tuned on held-out data to hit a recall target (default 95%). Model and rules are combined with OR, so either one can flag a case. |
| **Auditability.** Regulators inspect how decisions were made. | Every entity has an exact character span. Seriousness rules return the quoted evidence. Classifier n-gram weights can be inspected. |
| **Human in the loop.** | Cases are routed to review when serious, when the model is uncertain, when model and rules disagree, or when no suspect drug is found. |
| **LLMs where they are safe.** | The LLM only drafts summaries for cases a human will review anyway. Its output is checked against the source text to drop hallucinated drugs or reactions. It never sets seriousness. |
| **Runs anywhere.** | Summaries come from Claude, a local open-source model via Ollama (offline, data never leaves the machine), or a deterministic template. The system picks automatically and falls back if a model fails. |
| **Swappable models.** | The classifier and extractor sit behind interfaces (`ADEClassifier`, `EntityExtractor`). The TF-IDF baseline and the fine-tuned BiomedBERT model are interchangeable. |

## 3. Project structure

```
pharmasentinel/
├── src/pvsentinel/
│   ├── config.py                    # all tunables in one place
│   ├── schemas.py                   # Pydantic contracts (CaseInput, TriageResult, ...)
│   ├── data/
│   │   ├── loaders.py               # ADE Corpus V2 (Hugging Face), CSV
│   │   └── synthetic.py             # offline smoke-test data
│   ├── text/preprocess.py           # normalization, NegEx-style negation
│   ├── models/
│   │   ├── ade_classifier.py        # TF-IDF + LogReg baseline, recall-tuned threshold
│   │   ├── transformer_classifier.py# BiomedBERT fine-tuning (optional)
│   │   ├── entity_extractor.py      # drug / reaction extraction + negation
│   │   ├── term_coder.py            # char n-gram coding to preferred terms
│   │   ├── seriousness.py           # ICH E2A criteria with evidence
│   │   └── summarizer.py            # Claude / Ollama / template summaries + fallback
│   ├── triage/pipeline.py           # orchestration, priority, review routing
│   ├── evaluation/metrics.py        # recall-targeted thresholds, entity F1
│   ├── roi.py                       # business-impact model
│   └── api/app.py                   # FastAPI service
├── lexicons/                        # open drug list + reaction→PT→SOC map
├── scripts/  train.py, demo.py, check_llm.py, serve.py, smoke_test.py, run_production.py
└── tests/    30 unit + integration tests (incl. API auth/limits, fake Ollama server)
```

## 4. Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                   # 30 tests
python scripts/train.py --data synthetic # offline smoke run (metrics are NOT meaningful)
python scripts/demo.py                   # triage 5 realistic reports + ROI estimate
uvicorn pvsentinel.api.app:app --reload  # http://localhost:8000/docs
```

Real benchmark (this is what you report on your CV):

```bash
pip install -e ".[transformers]"
python scripts/train.py --data ade_corpus
```

### LLM summaries: three interchangeable backends

| `PVS_LLM_PROVIDER` | What runs | Needs |
|---|---|---|
| `auto` (default) | Claude if `ANTHROPIC_API_KEY` is set, else Ollama if running, else template | nothing |
| `ollama` | Local open-source LLM, fully offline | Ollama + a pulled model |
| `anthropic` | Claude API | `pip install -e ".[llm]"` + API key |
| `template` | Deterministic summary from the pipeline's findings | nothing |
| `none` | No summaries | nothing |

**Running on your own laptop with Ollama (no API key):**

```bash
ollama pull llama3.2:3b                  # ~2 GB, runs on most laptops
ollama serve                             # skip if the Ollama app is already running

python scripts/check_llm.py              # shows "Summarizer in use: ollama" + a sample summary
python scripts/demo.py                   # summaries now tagged [ollama]
```

Other models: `export PVS_OLLAMA_MODEL=qwen2.5:7b` (better JSON, needs ~8 GB RAM).
Windows PowerShell: `$env:PVS_OLLAMA_MODEL="qwen2.5:7b"`.
`/health` on the API reports which summarizer is active.

Example request:

```bash
curl -X POST localhost:8000/triage -H "Content-Type: application/json" -d '{
  "case_id": "EM-0087", "source": "email",
  "text": "Patient on warfarin presented with GI bleeding, went into cardiac arrest and died."}'
```

Returns `priority: P1_urgent`, `reporting_clock_days: 7`, the coded reactions
(Gastrointestinal haemorrhage, Cardiac arrest), the seriousness criteria with quoted
evidence, and the reasons the case was sent for human review.

## 4b. Production deployment (Docker)

One command starts the API and a local LLM together; no Python needed on the host.

```
copy .env.example .env               # Windows  (macOS/Linux: cp .env.example .env)
docker compose up -d --build         # first run downloads the LLM (~2 GB) once
docker compose ps                    # api should show "healthy"
python scripts/smoke_test.py         # 6 end-to-end checks against http://localhost:8000
docker compose logs -f api           # one log line per request, never report text
docker compose down                  # stop (the downloaded model is kept)
```

| File | Purpose |
|---|---|
| `Dockerfile` | 3 stages: build wheels with pinned versions, train the model, slim non-root runtime with a health check |
| `docker-compose.yml` | `ollama` + one-off `ollama-pull` + `api`, started in dependency order |
| `.env.example` | All runtime settings: LLM provider/model, API key, batch limit, workers, log level |
| `constraints.txt` | Exact library versions the image installs |
| `scripts/serve.py` | Production server: checks model and lexicons, runs multiple workers, structured logs |
| `scripts/smoke_test.py` | Post-deploy check of health, auth, triage, batch order and validation |
| `scripts/run_production.py`, `scripts/start_production.bat` | One-command production start without Docker |

Without Docker, the same production server runs directly: `python scripts/serve.py`.
Set `PVS_API_KEY` in `.env` whenever anyone else can reach the API; callers then send `X-API-Key`.

### Production without Docker

The same production server runs directly on Windows, using the Ollama installed on the machine:

```
scripts\start_production.bat        # Windows: double-click or run from a terminal
python scripts/run_production.py   # any OS, inside the activated .venv
```

The launcher creates `.venv` and installs the project on first run (the `.bat`), loads `.env`
(creating it from `.env.example`), checks the port, trains the model if missing, checks Ollama
(`--require-llm` makes a missing LLM an error), then starts `scripts/serve.py`.

## 5. Data

| Dataset | Use | Access |
|---|---|---|
| **ADE Corpus V2** (Gurulingappa et al., 2012): ~23.5k PubMed case-report sentences labelled ADE / not ADE, with drug–effect relations | Classifier training and benchmark; NER extension | Public, Hugging Face `ade-benchmark-corpus/ade_corpus_v2` |
| **n2c2 2018 Track 2**: clinical notes annotated for drugs and ADEs | Clinical-note NER (harder, more realistic) | Free, requires a data use agreement |
| **FDA FAERS** quarterly files | Signal detection extension (structured, no narratives) | Public |
| **SIDER** | Expand the reaction lexicon | Public |

The lexicons in `lexicons/` are small and illustrative. In production, use RxNorm for
drugs and MedDRA (licensed) for reactions. The file format is the same, so no code
changes are needed.

## 6. Evaluation plan

Report these on the ADE Corpus V2 held-out split:

- **Classifier:** recall at the chosen threshold (the safety KPI), precision, F1, PR-AUC,
  and false negatives (missed ADEs, listed one by one for error analysis).
- **Baseline vs transformer:** TF-IDF + LogReg vs fine-tuned BiomedBERT. Show the
  recall/precision trade-off and the latency/cost difference.
- **Extraction:** entity-level precision/recall/F1 (`entity_scores`) against the
  corpus's drug/effect annotations.
- **Seriousness rules:** precision/recall on a hand-labelled sample of about 200 narratives.
- **Operational:** `auto_deprioritised_rate`, the share of inbound volume that can go
  to sampled QC instead of full review. This number feeds the ROI model directly.

## 7. Business impact & ROI

`roi.py` models the impact on intake workload. The defaults are **assumptions** that
you replace with a target company's figures. The measured de-prioritization rate is
read automatically from `artifacts/metrics.json` after training on real data.

With the defaults (200k reports/year, 15 → 11 min per reviewed case, 25% of volume
de-prioritized with 20% QC sampling, $40/h, $400k/yr platform cost):

| Metric | Value |
|---|---|
| Reviewer hours saved / year | ~22.7k (≈12.6 FTE) |
| Gross savings | ~$0.91M |
| Net of platform cost | ~$0.51M |
| Payback | ~5 months |

Benefits not in the cash figure, worth stating in interviews:
- **Compliance risk:** serious cases jump the queue with a visible deadline, which
  lowers the risk of late reports. Add `late_reports_avoided × cost_per_late_report`
  once you have backlog data.
- **Scalability:** new channels such as social listening can be added without a matching rise in headcount.
- **Consistency:** the same text always gets the same seriousness assessment, with evidence.

## 8. Roadmap (what to build next)

1. **Transformer NER**: fine-tune token classification on the ADE Corpus V2 relation
   config or n2c2. Benchmark it against the lexicon extractor.
2. **Drug–reaction relation extraction**: link each reaction to its suspect drug.
3. **Expectedness**: check reactions against product labels (SIDER / SmPC) to tell
   *unexpected* serious cases (expedited) from expected ones.
4. **Duplicate detection**: embedding similarity across cases from different channels.
5. **Signal detection**: disproportionality analysis (PRR / ROR) on FAERS.
6. **MLOps**: MLflow tracking, Docker, drift monitoring on input text, and a
   feedback loop where reviewer corrections become training data.

## 9. Resume bullets (fill in your measured numbers)

- Built **PharmaSentinel**, an end-to-end pharmacovigilance NLP pipeline that detects
  adverse drug events in free text, extracts and codes drugs and reactions, scores
  seriousness against ICH E2A, and assigns regulatory-deadline priority. Served via FastAPI.
- Tuned the classifier for patient safety: **__% recall at __% precision** on ADE Corpus V2
  (~23.5k sentences). Fine-tuned **BiomedBERT** and compared it against a TF-IDF baseline
  (**+__ F1**).
- Designed human-in-the-loop routing and **hallucination-guarded LLM summarization**
  with pluggable backends (Claude API or an on-premise open-source model via Ollama),
  so patient text can stay on local infrastructure. Includes automatic fallback.
- Modelled business impact: **~__ reviewer hours/year saved** by safely de-prioritizing
  **__%** of inbound volume. Delivered with 30 automated tests and a Docker Compose deployment.

## 10. Limitations & responsible use

This is a portfolio project, not a validated medical device or GxP system. Real
deployment needs computer-system validation, MedDRA licensing, PHI de-identification,
regional regulatory clocks and expectedness logic, and sign-off by a qualified safety
physician. The regulatory timelines in the code are simplified defaults.
