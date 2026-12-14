import pytest
from sklearn.model_selection import train_test_split

from pvsentinel.config import settings
from pvsentinel.data import synthetic
from pvsentinel.models.ade_classifier import TfidfADEClassifier
from pvsentinel.models.entity_extractor import LexiconEntityExtractor, load_wordlist
from pvsentinel.models.term_coder import TermCoder
from pvsentinel.triage.pipeline import TriagePipeline


@pytest.fixture(scope="session")
def coder() -> TermCoder:
    return TermCoder.from_csv(settings.paths.reaction_lexicon)


@pytest.fixture(scope="session")
def extractor(coder) -> LexiconEntityExtractor:
    return LexiconEntityExtractor(load_wordlist(settings.paths.drug_lexicon), coder)


@pytest.fixture(scope="session")
def classifier() -> TfidfADEClassifier:
    df = synthetic.generate(n=1500)
    fit, cal = train_test_split(df, test_size=0.25, stratify=df["label"], random_state=0)
    model = TfidfADEClassifier().fit(fit["text"], fit["label"])
    model.calibrate_threshold(cal["text"], cal["label"])
    return model


@pytest.fixture(scope="session")
def pipeline(classifier, extractor) -> TriagePipeline:
    return TriagePipeline(classifier=classifier, extractor=extractor)
