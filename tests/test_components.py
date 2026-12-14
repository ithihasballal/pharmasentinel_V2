import numpy as np

from pvsentinel.evaluation.metrics import entity_scores, threshold_for_recall
from pvsentinel.models.seriousness import assess_seriousness
from pvsentinel.roi import ROIInputs, estimate_roi
from pvsentinel.text.preprocess import is_negated


def test_negation_detected_within_clause():
    text = "Patient denies rash after starting ibuprofen."
    assert is_negated(text, text.index("rash"))


def test_negation_does_not_cross_clause_break():
    text = "No fever, but severe rash developed."
    assert not is_negated(text, text.index("rash"))


def test_extractor_finds_and_codes_entities(extractor):
    ents = extractor.extract("She developed hives and was throwing up after amoxicillin.")
    drugs = {e.text.lower() for e in ents if e.label == "DRUG"}
    codes = {e.preferred_term for e in ents if e.label == "REACTION"}
    assert drugs == {"amoxicillin"}
    assert codes == {"Urticaria", "Vomiting"}


def test_longest_match_wins(extractor):
    ents = extractor.extract("Collapsed with anaphylactic shock after penicillin.")
    assert [e.preferred_term for e in ents if e.label == "REACTION"] == ["Anaphylactic shock"]


def test_term_coder_handles_typos(coder):
    assert coder.code("diarhea").preferred_term == "Diarrhoea"
    assert coder.code("quarterly revenue") is None


def test_seriousness_criteria_ordered_by_urgency():
    s = assess_seriousness("Admitted to hospital, moved to the ICU and later died.")
    assert s.is_serious
    assert s.criteria[:3] == ["death", "life_threatening", "hospitalization"]


def test_negated_seriousness_is_ignored():
    assert not assess_seriousness("Mild nausea; patient was not hospitalized.").is_serious


def test_threshold_meets_recall_target():
    y = np.array([0, 0, 1, 1, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.6, 0.2, 0.7])
    t = threshold_for_recall(y, s, 1.0)
    assert ((s >= t) & (y == 1)).sum() == y.sum()


def test_entity_scores():
    out = entity_scores([{"rash", "nausea"}], [{"rash", "fever"}])
    assert out == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_roi_savings_grow_with_deprioritised_share():
    low = estimate_roi(ROIInputs(auto_deprioritised_rate=0.1))
    high = estimate_roi(ROIInputs(auto_deprioritised_rate=0.5))
    assert high.hours_saved > low.hours_saved > 0
