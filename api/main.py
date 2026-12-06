"""REST API"""
import json
import logging
import os
import threading
from collections import deque
from pathlib import Path
from time import perf_counter

import pandas as pd
import redis
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from src.features_core import window_features_last
from src.models.load_model import load_final_model
from src.streaming.scoring import DATASET, prediction_key

log = logging.getLogger('api')
MODELS = Path(__file__).resolve().parents[1] / 'models'
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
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

# Простой мониторинг в памяти процесса (без внешних зависимостей).
# Формат /metrics совместим с Prometheus, поэтому позже его можно подключить как есть.
LATENCY_WINDOW = 1000  # по скольким последним запросам считаются квантили
BUCKETS_MS = (5, 10, 25, 50, 100, 250)
_lock = threading.Lock()
_stats = {'requests': 0, 'alerts': 0, 'errors': 0, 'latency_sum_ms': 0.0,
          'prob_sum': 0.0, 'buckets': [0] * len(BUCKETS_MS), 'slow_50ms': 0,
          'stream_reads': 0, 'stream_alerts': 0}
_latencies = deque(maxlen=LATENCY_WINDOW)


def _record(latency_ms, proba, alert):
    with _lock:
        _stats['requests'] += 1
        _stats['alerts'] += int(alert)
        _stats['latency_sum_ms'] += latency_ms
        _stats['prob_sum'] += proba
        _stats['slow_50ms'] += int(latency_ms >= 50)
        for i, b in enumerate(BUCKETS_MS):
            if latency_ms <= b:
                _stats['buckets'][i] += 1
        _latencies.append(latency_ms)


def _quantile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


@app.get('/metrics')
def metrics():
    """Метрики сервиса в текстовом формате Prometheus."""
    with _lock:
        s = dict(_stats)
        buckets = list(_stats['buckets'])
        lat = list(_latencies)
    n = s['requests']
    lines = [
        '# TYPE predict_requests_total counter',
        f'predict_requests_total {n}',
        '# TYPE predict_alerts_total counter',
        f'predict_alerts_total {s["alerts"]}',
        '# TYPE predict_slow_requests_total counter',
        f'predict_slow_requests_total {s["slow_50ms"]}',
        '# TYPE predict_alert_rate gauge',
        f'predict_alert_rate {s["alerts"] / n if n else 0.0:.6f}',
        '# TYPE predict_probability_mean gauge',
        f'predict_probability_mean {s["prob_sum"] / n if n else 0.0:.6f}',
        '# TYPE stream_prediction_reads_total counter',
        f'stream_prediction_reads_total {s["stream_reads"]}',
        '# TYPE stream_prediction_alerts_total counter',
        f'stream_prediction_alerts_total {s["stream_alerts"]}',
        '# TYPE predict_latency_ms histogram',
    ]
    lines += [f'predict_latency_ms_bucket{{le="{b}"}} {c}' for b, c in zip(BUCKETS_MS, buckets)]
    lines += [f'predict_latency_ms_bucket{{le="+Inf"}} {n}',
              f'predict_latency_ms_sum {s["latency_sum_ms"]:.3f}',
              f'predict_latency_ms_count {n}',
              '# TYPE predict_latency_ms_quantile gauge']
    for q in (0.5, 0.95, 0.99):
        lines.append(f'predict_latency_ms_quantile{{q="{q}"}} {_quantile(lat, q):.3f}')
    return Response('\n'.join(lines) + '\n', media_type='text/plain; version=0.0.4')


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
    latency_ms = (perf_counter() - t0) * 1000
    alert = proba >= threshold
    _record(latency_ms, proba, alert)
    log.debug('predict engine=%s время %.1f мс', req.engine_id, latency_ms)
    return PredictResponse(
        engine_id=req.engine_id,
        cycle=req.readings[-1].cycle,
        probability=proba,
        threshold=threshold,
        alert=alert,
    )


_redis = None


def get_redis():
    global _redis
    if _redis is None:
        _redis = redis.Redis.from_url(REDIS_URL, decode_responses=True,
                                      socket_connect_timeout=2, socket_timeout=2)
    return _redis


@app.get('/engines/{engine_id}/prediction', response_model=PredictResponse)
def stream_prediction(engine_id: int):
    """Последний прогноз двигателя, посчитанный consumer по потоку Kafka (читается из Redis)."""
    try:
        raw = get_redis().get(prediction_key(engine_id))
    except redis.RedisError:
        raise HTTPException(503, 'online-хранилище недоступно')
    if raw is None:
        raise HTTPException(404, f'для двигателя {engine_id} прогноза в потоке пока нет '
                                 f'(набор {DATASET}, нужно не меньше {MIN_HISTORY} циклов)')
    p = json.loads(raw)
    with _lock:
        _stats['stream_reads'] += 1
        _stats['stream_alerts'] += int(p['alert'])
    return PredictResponse(engine_id=engine_id, **p)
