"""Run a handful of realistic inbound reports through the full triage pipeline
and print the resulting work queue plus the ROI estimate.

    python scripts/demo.py
"""

from __future__ import annotations

from pvsentinel.metrics_from_artifacts import load_auto_deprioritised_rate
from pvsentinel.roi import ROIInputs, report
from pvsentinel.schemas import CaseInput, Source
from pvsentinel.triage.pipeline import TriagePipeline

CASES = [
    CaseInput(case_id="CC-1042", source=Source.CALL_CENTER,
              text="Caller says her father started carbamazepine last month, developed a skin rash with "
                   "skin peeling and was admitted to hospital. Doctors suspect Stevens-Johnson syndrome."),
    CaseInput(case_id="SM-2210", source=Source.SOCIAL_MEDIA,
              text="Been on sertraline 2 weeks, the nausea and headache are rough but getting better."),
    CaseInput(case_id="EM-0087", source=Source.EMAIL,
              text="Patient on warfarin presented with GI bleeding, went into cardiac arrest and died."),
    CaseInput(case_id="CC-1043", source=Source.CALL_CENTER,
              text="Customer asks whether metformin can be taken with food. No side effects."),
    CaseInput(case_id="LT-0311", source=Source.LITERATURE,
              text="A 58-year-old man denies rash or fever after 6 weeks of allopurinol."),
]


def main() -> None:
    pipeline = TriagePipeline.from_settings()
    results = sorted(pipeline.run_batch(CASES), key=lambda r: r.priority.value)

    print(f"{'case':<9} {'priority':<12} {'p(ADE)':>6}  {'clock':>5}  review  reactions -> coded")
    print("-" * 100)
    for r in results:
        rx = ", ".join(f"{e.text}{' (negated)' if e.negated else ''} -> {e.preferred_term}" for e in r.reactions)
        clock = f"{r.reporting_clock_days}d" if r.reporting_clock_days else "-"
        print(f"{r.case_id:<9} {r.priority.value:<12} {r.ade_probability:>6.2f}  {clock:>5}  "
              f"{'yes' if r.needs_human_review else 'no':<6}  {rx or '-'}")
        if r.seriousness.criteria:
            print(f"{'':<9} seriousness: {r.seriousness.criteria}  evidence: {r.seriousness.evidence}")
        if r.case_summary:
            print(f"{'':<9} summary [{r.case_summary.generated_by}]: {r.case_summary.summary}")

    print()
    print(report(ROIInputs(auto_deprioritised_rate=load_auto_deprioritised_rate(default=0.25))))


if __name__ == "__main__":
    main()
