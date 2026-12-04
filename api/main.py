"""REST API"""
import json
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.features_core import window_features_last
from src.models.load_model import load_final_model

log = logging.getLogger('api')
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


class PredictResponse(BaseModel):
    engine_id: int
    cycle: int
    probability: float
    threshold: float
    alert: bool


app = FastAPI(title='API предсказания выхода из строя двигателя')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = perf_counter()
    rows = []
    for r in req.readings:
        row = {'unit_id': req.engine_id, 'cycle': r.cycle}
        row.update(zip(OPS, r.op_settings))
        row.update(zip(SENSORS, r.sensors))
        rows.append(row)
    df = pd.DataFrame(rows)
    x = window_features_last(df, sensor_cols)
    proba = float(model.predict_proba(x[feats].to_numpy().reshape(1, -1))[:, 1][0])
    log.debug('predict engine=%s время %.1f мс', req.engine_id, (perf_counter() - t0) * 1000)
    return PredictResponse(
        engine_id=req.engine_id,
        cycle=req.readings[-1].cycle,
        probability=proba,
        threshold=threshold,
        alert=proba >= threshold,
    )