from pathlib import Path

import pytest

from src.models.load_model import check_versions, load_final_model, smoke_test

MODELS = Path(__file__).resolve().parents[1] / 'models'
pytestmark = pytest.mark.skipif(
    not (MODELS / 'final_model.joblib').exists(), reason='нет models/ (запустите protocol)')


def test_load_final_model_returns_features():
    model, feats = load_final_model()
    assert len(feats) == 100


def test_smoke_test_returns_probabilities():
    model, feats = load_final_model()
    proba = smoke_test(model, feats)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_versions_check_runs():
    assert isinstance(check_versions(), list)