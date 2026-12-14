"""End-to-end triage: text in, prioritised and reviewable case out.

Flow:  classify ADE  ->  extract drugs/reactions  ->  code reactions
       ->  assess seriousness  ->  assign priority + reporting clock
       ->  decide human review  ->  reviewer summary (Claude / Ollama / template)
"""

from __future__ import annotations

from dataclasses import dataclass

from pvsentinel.config import Settings, settings as default_settings
from pvsentinel.models.ade_classifier import ADEClassifier, TfidfADEClassifier
from pvsentinel.models.entity_extractor import EntityExtractor, LexiconEntityExtractor, load_wordlist
from pvsentinel.models.seriousness import assess_seriousness
from pvsentinel.models.summarizer import Summarizer, build_summarizer
from pvsentinel.models.term_coder import TermCoder
from pvsentinel.schemas import CaseInput, Priority, TriageResult

# Simplified expedited-reporting clocks in calendar days. Real timelines depend on
# region (FDA, EMA, CDSCO), product status (marketed vs investigational) and
# expectedness. Treat these as configurable defaults, not regulatory advice.
REPORTING_CLOCK_DAYS = {
    Priority.P1_URGENT: 7,
    Priority.P2_SERIOUS: 15,
    Priority.P3_ROUTINE: 90,
    Priority.P4_NO_ADE: None,
}
UNCERTAINTY_BAND = 0.15


@dataclass
class TriagePipeline:
    classifier: ADEClassifier
    extractor: EntityExtractor
    summarizer: Summarizer | None = None

    @classmethod
    def from_settings(cls, cfg: Settings = default_settings) -> "TriagePipeline":
        coder = TermCoder.from_csv(cfg.paths.reaction_lexicon, cfg.model.term_match_min_score)
        extractor = LexiconEntityExtractor(load_wordlist(cfg.paths.drug_lexicon), coder)
        classifier = TfidfADEClassifier.load(cfg.paths.classifier)
        return cls(classifier=classifier, extractor=extractor, summarizer=build_summarizer(cfg.llm))

    def run(self, case: CaseInput) -> TriageResult:
        return self.run_batch([case])[0]

    def run_batch(self, cases: list[CaseInput]) -> list[TriageResult]:
        probs = self.classifier.predict_proba([c.text for c in cases])
        return [self._triage(case, float(p)) for case, p in zip(cases, probs)]

    def _triage(self, case: CaseInput, prob: float) -> TriageResult:
        entities = self.extractor.extract(case.text)
        drugs = [e for e in entities if e.label == "DRUG"]
        reactions = [e for e in entities if e.label == "REACTION"]
        affirmed_reactions = [r for r in reactions if not r.negated]

        model_says_ade = prob >= self.classifier.threshold
        rules_say_ade = bool(drugs) and bool(affirmed_reactions)
        # Union of model and rules: in safety, recall beats precision.
        has_ade = model_says_ade or rules_say_ade

        seriousness = assess_seriousness(case.text)
        priority = self._priority(has_ade, seriousness.criteria)

        reasons: list[str] = []
        if has_ade and seriousness.is_serious:
            reasons.append("serious_case")
        if abs(prob - self.classifier.threshold) < UNCERTAINTY_BAND:
            reasons.append("model_uncertain")
        if model_says_ade != rules_say_ade:
            reasons.append("model_rules_disagree")
        if has_ade and not drugs:
            reasons.append("no_suspect_drug_identified")

        result = TriageResult(
            case_id=case.case_id,
            ade_probability=round(prob, 4),
            has_ade=has_ade,
            drugs=drugs,
            reactions=reactions,
            seriousness=seriousness,
            priority=priority,
            reporting_clock_days=REPORTING_CLOCK_DAYS[priority],
            is_valid_icsr=bool(drugs) and bool(affirmed_reactions),
            needs_human_review=bool(reasons),
            review_reasons=reasons,
        )
        # Summaries only for cases a person will read; saves LLM time and cost.
        if result.needs_human_review and self.summarizer is not None:
            result.case_summary = self.summarizer.summarize(case.text, result)
        return result

    @staticmethod
    def _priority(has_ade: bool, criteria: list[str]) -> Priority:
        if not has_ade:
            return Priority.P4_NO_ADE
        if {"death", "life_threatening"} & set(criteria):
            return Priority.P1_URGENT
        if criteria:
            return Priority.P2_SERIOUS
        return Priority.P3_ROUTINE
