from fastapi.testclient import TestClient

from pvsentinel.api import app as api_module
from pvsentinel.schemas import CaseInput, Priority


def test_fatal_case_is_p1_with_short_clock(pipeline):
    r = pipeline.run(CaseInput(case_id="1", text="Patient on warfarin had GI bleeding and died."))
    assert r.has_ade and r.priority == Priority.P1_URGENT
    assert r.reporting_clock_days == 7
    assert r.is_valid_icsr and r.needs_human_review


def test_hospitalisation_is_p2(pipeline):
    r = pipeline.run(CaseInput(case_id="2", text="Developed seizure on clozapine and was admitted to hospital."))
    assert r.priority == Priority.P2_SERIOUS


def test_non_serious_ade_is_p3(pipeline):
    r = pipeline.run(CaseInput(case_id="3", text="Started sertraline and now I have nausea."))
    assert r.priority == Priority.P3_ROUTINE


def test_no_ade_is_p4(pipeline):
    r = pipeline.run(CaseInput(case_id="4", text="Asked whether metformin can be taken with food."))
    assert r.priority == Priority.P4_NO_ADE
    assert r.reporting_clock_days is None


def test_negated_reaction_is_not_valid_case(pipeline):
    r = pipeline.run(CaseInput(case_id="5", text="Patient denies rash after starting ibuprofen."))
    assert not r.is_valid_icsr
    assert all(e.negated for e in r.reactions)


def test_api_triage_and_batch_ordering(pipeline):
    with TestClient(api_module.app) as client:
        api_module._state["pipeline"] = pipeline  # inject the test model
        assert client.get("/health").json()["model_loaded"]

        single = client.post("/triage", json={"case_id": "x", "text": "Rash after amoxicillin."})
        assert single.status_code == 200 and single.json()["has_ade"]

        batch = client.post("/triage/batch", json=[
            {"case_id": "a", "text": "Question about the price of lisinopril."},
            {"case_id": "b", "text": "Collapsed with anaphylactic shock after amoxicillin and died."},
        ]).json()
        assert [c["case_id"] for c in batch] == ["b", "a"]


def test_api_rejects_empty_text(pipeline):
    with TestClient(api_module.app) as client:
        api_module._state["pipeline"] = pipeline
        assert client.post("/triage", json={"case_id": "x", "text": ""}).status_code == 422
