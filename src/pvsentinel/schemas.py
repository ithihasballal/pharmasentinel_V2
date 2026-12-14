"""Typed data contracts shared by the pipeline, the API and the tests."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Source(str, Enum):
    CALL_CENTER = "call_center"
    EMAIL = "email"
    SOCIAL_MEDIA = "social_media"
    LITERATURE = "literature"
    CLINICAL_TRIAL = "clinical_trial"
    OTHER = "other"


class Priority(str, Enum):
    P1_URGENT = "P1_urgent"        # fatal / life-threatening: shortest reporting clock
    P2_SERIOUS = "P2_serious"      # other serious criteria met
    P3_ROUTINE = "P3_routine"      # ADE present, non-serious
    P4_NO_ADE = "P4_no_ade"        # no adverse event detected: sampled QC only


class CaseInput(BaseModel):
    case_id: str = Field(..., examples=["CASE-0001"])
    text: str = Field(..., min_length=1, max_length=20_000,
                      description="Free-text narrative, message or note (max 20,000 characters).")
    source: Source = Source.OTHER


class Entity(BaseModel):
    text: str
    label: str                       # "DRUG" or "REACTION"
    start: int
    end: int
    negated: bool = False
    preferred_term: str | None = None  # normalised reaction term
    system_organ_class: str | None = None
    match_score: float | None = None


class SeriousnessAssessment(BaseModel):
    is_serious: bool
    criteria: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class CaseSummary(BaseModel):
    summary: str
    patient: str | None = None
    suspect_drugs: list[str] = Field(default_factory=list)
    reactions: list[str] = Field(default_factory=list)
    onset: str | None = None
    outcome: str = "unknown"
    generated_by: str = Field(description="anthropic, ollama or template")


class TriageResult(BaseModel):
    case_id: str
    ade_probability: float
    has_ade: bool
    drugs: list[Entity]
    reactions: list[Entity]
    seriousness: SeriousnessAssessment
    priority: Priority
    reporting_clock_days: int | None
    is_valid_icsr: bool = Field(
        description="Minimum criteria for a valid case: an identifiable drug and an adverse reaction."
    )
    needs_human_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    case_summary: CaseSummary | None = None
