"""Synthetic case narratives for smoke tests and demos.

Not a substitute for real data: metrics on this set only prove the code runs. Use
ADE Corpus V2 (``loaders.load_ade_corpus_v2``) for any reported results.
"""

from __future__ import annotations

import random

import pandas as pd

DRUGS = ["warfarin", "metformin", "atorvastatin", "amoxicillin", "sertraline", "lisinopril",
         "ibuprofen", "methotrexate", "pembrolizumab", "carbamazepine", "clozapine", "semaglutide"]
REACTIONS = ["rash", "nausea", "dizziness", "headache", "muscle pain", "hives", "vomiting",
             "shortness of breath", "liver injury", "seizure", "bleeding", "fatigue", "palpitations"]
PATIENTS = ["A 64-year-old woman", "A 45-year-old man", "The patient", "My mother", "I",
            "A 30-year-old female", "An elderly male"]
SERIOUS_TAILS = ["", "", "", " and was admitted to hospital", " and was transferred to the ICU",
                 " and later died", " requiring an emergency room visit"]

ADE_TEMPLATES = [
    "{p} developed {r} two days after starting {d}{s}.",
    "{p} experienced severe {r} while taking {d}{s}.",
    "After the dose of {d} was increased, {p_lower} reported {r}{s}.",
    "{d} was discontinued because of {r}{s}.",
    "Started {d} last week and now I have terrible {r}{s}.",
    "{p} presented with {r} attributed to {d} therapy{s}.",
]
NON_ADE_TEMPLATES = [
    "{p} has been taking {d} for three years with no side effects.",
    "{p} denies {r} after starting {d}.",
    "Requesting a refill of {d}; no adverse events reported.",
    "{p} asked whether {d} can be taken with food.",
    "{d} was prescribed for hypertension and is well tolerated.",
    "{p} reports {r} that began before {d} was started and is unrelated to treatment.",
    "Question about the price of {d} at the local pharmacy.",
    "Follow-up visit: blood pressure controlled on {d}, no complaints.",
]


def generate(n: int = 2000, ade_rate: float = 0.4, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        is_ade = rng.random() < ade_rate
        p = rng.choice(PATIENTS)
        fields = {
            "p": p,
            "p_lower": p if p == "I" else p[0].lower() + p[1:],
            "d": rng.choice(DRUGS),
            "r": rng.choice(REACTIONS),
            "s": rng.choice(SERIOUS_TAILS) if is_ade else "",
        }
        template = rng.choice(ADE_TEMPLATES if is_ade else NON_ADE_TEMPLATES)
        rows.append({"text": template.format(**fields), "label": int(is_ade)})
    return pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
