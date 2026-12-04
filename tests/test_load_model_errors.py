import json

import joblib
import numpy as np
import pytest

from src.models import load_model


class WrongSize:
    n_features_in_ = 5

    def predict_proba(self, x):
        raise AssertionError('не должен вызываться')


class OutOfRange:
    def predict_proba(self, x):
        return np.full((len(x), 2), 1.5)


def test_missing_model_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(load_model, 'MODELS', tmp_path)
    with pytest.raises(load_model.ModelLoadError, match='нет файла'):
        load_model.load_final_model()


def test_feature_count_mismatch_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(load_model, 'MODELS', tmp_path)
    joblib.dump(WrongSize(), tmp_path / 'final_model.joblib')
    (tmp_path / 'final_model_features.json').write_text(json.dumps(['a', 'b', 'c']), encoding='utf-8')
    (tmp_path / 'environment.json').write_text('{"python": "x", "packages": {}}', encoding='utf-8')
    with pytest.raises(load_model.ModelLoadError, match='признаков'):
        load_model.load_final_model()


def test_smoke_test_rejects_out_of_range_probabilities():
    with pytest.raises(load_model.ModelLoadError, match='диапазон'):
        load_model.smoke_test(OutOfRange(), ['a', 'b'])
