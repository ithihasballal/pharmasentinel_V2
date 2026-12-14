"""Business-impact model for AI-assisted case intake.

All defaults are placeholder ASSUMPTIONS for illustration. Replace them with the
figures of the organisation you are pitching to (case volumes, reviewer cost,
minutes per case). The point of the model is the structure, not the defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ROIInputs:
    annual_cases: int = 200_000               # incoming reports per year (assumption)
    manual_minutes_per_case: float = 15.0     # intake + triage + coding by a human (assumption)
    assisted_minutes_per_case: float = 11.0   # reviewer verifies a pre-filled case (assumption)
    loaded_hourly_cost: float = 40.0          # fully loaded reviewer cost, USD (assumption)
    auto_deprioritised_rate: float = 0.25     # measured by train.py: share routed to sampled QC only
    qc_sample_rate: float = 0.20              # share of de-prioritised cases still spot-checked
    annual_platform_cost: float = 400_000.0   # hosting, LLM calls, MLOps, validation, staff (assumption)
    late_reports_avoided: int = 0             # optional: from backlog analysis
    cost_per_late_report: float = 0.0         # optional: remediation/inspection cost per late case


@dataclass(frozen=True)
class ROIResult:
    baseline_hours: float
    assisted_hours: float
    hours_saved: float
    fte_saved: float
    gross_savings: float
    compliance_savings: float
    net_savings: float
    roi_pct: float
    payback_months: float | None


FTE_HOURS_PER_YEAR = 1_800


def estimate_roi(inp: ROIInputs = ROIInputs()) -> ROIResult:
    baseline_hours = inp.annual_cases * inp.manual_minutes_per_case / 60

    deprioritised = inp.annual_cases * inp.auto_deprioritised_rate
    reviewed = inp.annual_cases - deprioritised
    qc_cases = deprioritised * inp.qc_sample_rate
    assisted_hours = (reviewed * inp.assisted_minutes_per_case
                      + qc_cases * inp.manual_minutes_per_case) / 60

    hours_saved = baseline_hours - assisted_hours
    gross = hours_saved * inp.loaded_hourly_cost
    compliance = inp.late_reports_avoided * inp.cost_per_late_report
    net = gross + compliance - inp.annual_platform_cost
    monthly_benefit = (gross + compliance) / 12

    return ROIResult(
        baseline_hours=round(baseline_hours),
        assisted_hours=round(assisted_hours),
        hours_saved=round(hours_saved),
        fte_saved=round(hours_saved / FTE_HOURS_PER_YEAR, 1),
        gross_savings=round(gross),
        compliance_savings=round(compliance),
        net_savings=round(net),
        roi_pct=round(100 * net / inp.annual_platform_cost, 1) if inp.annual_platform_cost else float("inf"),
        payback_months=round(inp.annual_platform_cost / monthly_benefit, 1) if monthly_benefit > 0 else None,
    )


def report(inp: ROIInputs = ROIInputs()) -> str:
    res = estimate_roi(inp)
    lines = ["ROI estimate (inputs are assumptions; replace with real figures)", "-" * 60]
    lines += [f"  {k:<28} {v:>14,}" if isinstance(v, int) else f"  {k:<28} {v:>14}" for k, v in asdict(inp).items()]
    lines += ["-" * 60]
    lines += [f"  {k:<28} {v:>14,}" if isinstance(v, (int, float)) and v is not None else f"  {k:<28} {v!s:>14}"
              for k, v in asdict(res).items()]
    return "\n".join(lines)
