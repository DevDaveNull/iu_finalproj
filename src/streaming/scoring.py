"""Скоринг в потоке: окно сырых показаний двигателя -> вероятность отказа.

Признаки считает та же функция, что и в API (features_core.window_features_last),
поэтому поток, API и обучение используют одни формулы.
"""
import json
from pathlib import Path

import pandas as pd

from src.features_core import WINDOWS, window_features_last

MODELS = Path(__file__).resolve().parents[2] / 'models'
DATASET = 'test_fd001'
NEED = max(WINDOWS) + 1   # 11 циклов: изменение за 10 циклов требует 11-й точки
SENSORS = [f'sensor_{i}' for i in range(1, 22)]
OPS = ['op_setting_1', 'op_setting_2', 'op_setting_3']


def prediction_key(unit_id, dataset=DATASET):
    return f'prediction:{dataset}:{int(unit_id)}'


def window_ready(hist):
    """В окне есть NEED последних циклов, и они идут подряд."""
    if len(hist) < NEED:
        return False
    cycles = [h['cycle'] for h in hist[-NEED:]]
    return all(b - a == 1 for a, b in zip(cycles, cycles[1:]))


def window_frame(hist):
    """Окно из Redis -> таблица в том же виде, что и запрос к /predict."""
    rows = []
    for h in hist[-NEED:]:
        row = {'cycle': h['cycle']}
        row.update(zip(OPS, h['ops']))
        row.update(zip(SENSORS, h['sensors']))
        rows.append(row)
    return pd.DataFrame(rows)


class Scorer:
    def __init__(self, model, feats, threshold):
        self.model = model
        self.feats = feats
        self.threshold = threshold
        self.sensor_cols = [c for c in feats if c.startswith('sensor_') and '_' not in c[7:]]

    def score(self, hist):
        """Прогноз для последнего цикла окна или None, если истории пока не хватает."""
        if not window_ready(hist):
            return None
        x = window_features_last(window_frame(hist), self.sensor_cols)
        proba = float(self.model.predict_proba(x[self.feats].to_numpy().reshape(1, -1))[:, 1][0])
        return {'cycle': hist[-1]['cycle'], 'probability': proba,
                'threshold': self.threshold, 'alert': bool(proba >= self.threshold)}


def load_scorer():
    from src.models.load_model import load_final_model
    model, feats = load_final_model()
    threshold = json.loads((MODELS / 'final_protocol.json').read_text(encoding='utf-8'))['threshold']
    return Scorer(model, feats, threshold)
