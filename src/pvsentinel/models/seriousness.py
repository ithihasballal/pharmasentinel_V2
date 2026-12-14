"""Seriousness assessment based on the ICH E2A criteria.

A case is serious if the event results in death, is life-threatening, requires or
prolongs hospitalisation, causes persistent disability, is a congenital anomaly, or
is otherwise medically important. Rules give an auditable first pass; every serious
or borderline call is routed to a human reviewer by the triage pipeline.
"""

from __future__ import annotations

import re

from pvsentinel.schemas import SeriousnessAssessment
from pvsentinel.text.preprocess import is_negated

SERIOUSNESS_PATTERNS: dict[str, list[str]] = {
    "death": [r"\bdied\b", r"\bdeath\b", r"\bfatal\b", r"\bpassed away\b", r"\bdeceased\b"],
    "life_threatening": [
        r"life[- ]threatening", r"\bicu\b", r"intensive care", r"\bintubat\w*",
        r"cardiac arrest", r"anaphylactic shock", r"resuscitat\w*", r"\bcpr\b",
    ],
    "hospitalization": [
        r"hospitali[sz]\w*", r"admitted to (the )?hospital", r"\badmitted\b",
        r"emergency room", r"\ber\b visit", r"\bed\b visit", r"prolonged (hospital )?stay",
    ],
    "disability": [
        r"permanent(ly)? (damage|disab\w*|loss)", r"\bdisabled\b", r"unable to (walk|work)",
        r"lost (her|his|their) (vision|hearing)",
    ],
    "congenital_anomaly": [r"birth defect", r"congenital", r"malformation"],
    "medically_important": [
        r"stevens[- ]johnson", r"agranulocytosis", r"liver failure", r"seizure",
        r"suicid\w*", r"rhabdomyolysis", r"anaphyla\w*",
    ],
}

_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in SERIOUSNESS_PATTERNS.items()}

# Most to least urgent; drives the reporting clock.
SEVERITY_ORDER = ["death", "life_threatening", "hospitalization", "disability",
                  "congenital_anomaly", "medically_important"]


def assess_seriousness(text: str) -> SeriousnessAssessment:
    criteria: list[str] = []
    evidence: list[str] = []
    for criterion in SEVERITY_ORDER:
        for pattern in _COMPILED[criterion]:
            match = pattern.search(text)
            if match and not is_negated(text, match.start()):
                criteria.append(criterion)
                evidence.append(match.group(0))
                break
    return SeriousnessAssessment(is_serious=bool(criteria), criteria=criteria, evidence=evidence)
