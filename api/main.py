"""REST API"""
import json
import time
from src.features_core import window_features, window_features_last

from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.features_core import window_features
from src.models.load_model import load_final_model

MODELS = Path(__file__).resolve().parents[1] / 'models'
MIN_HISTORY = 11  # самое длинное окно 10 циклов + 1
SENSORS = [f'sensor_{i}' for i in range(1, 22)]
OPS = ['op_setting_1', 'op_setting_2', 'op_setting_3']

model, feats = load_final_model()
threshold = json.loads((MODELS / 'final_protocol.json').read_text(encoding='utf-8'))['threshold']
sensor_cols = [c for c in feats if c.startswith('sensor_') and '_' not in c[7:]]


class Reading(BaseModel):
    cycle: int = Field(ge=1)
    op_settings: list[float] = Field(min_length=3, max_length=3)
    sensors: list[float] = Field(min_length=21, max_length=21)


class PredictRequest(BaseModel):
    engine_id: int = Field(ge=1)
    readings: list[Reading] = Field(min_length=MIN_HISTORY)

    @field_validator('readings')
    @classmethod
    def cycles_consecutive(cls, readings):
        cycles = [r.cycle for r in readings]
        if any(b - a != 1 for a, b in zip(cycles, cycles[1:])):
            raise ValueError('номера циклов должны идти подряд')
        return readings


app = FastAPI(title='API предсказания выхода из строя оборудования двигателя)')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    rows = []
    for r in req.readings:
        row = {'unit_id': req.engine_id, 'cycle': r.cycle}
        row.update(zip(OPS, r.op_settings))
        row.update(zip(SENSORS, r.sensors))
        rows.append(row)
    df = pd.DataFrame(rows)
    t1 = time.perf_counter()

    x = window_features_last(df, sensor_cols)
    t2 = time.perf_counter()

    proba = float(model.predict_proba(x[feats].to_numpy().reshape(1, -1))[:, 1][0])
    t3 = time.perf_counter()

    print(f'сборка {1000*(t1-t0):.1f} мс | признаки {1000*(t2-t1):.1f} мс | модель {1000*(t3-t2):.1f} мс')
    return {
        'engine_id': req.engine_id,
        'cycle': req.readings[-1].cycle,
        'probability': round(proba, 6),
        'threshold': threshold,
        'alert': proba >= threshold,
    }