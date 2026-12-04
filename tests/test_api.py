import copy

import pytest
from fastapi.testclient import TestClient

from api.main import app, threshold

client = TestClient(app)
BODY = {
    'engine_id': 1,
    'readings': [{'cycle': c, 'op_settings': [0.0, 0.0, 100.0], 'sensors': [500.0] * 21}
                 for c in range(1, 12)],
}


def test_health():
    assert client.get('/health').json() == {'status': 'ok'}


def test_health_rejects_post():
    assert client.post('/health').status_code == 405


def test_predict_response_format():
    r = client.post('/predict', json=BODY)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {'engine_id', 'cycle', 'probability', 'threshold', 'alert'}
    assert body['engine_id'] == 1
    assert body['cycle'] == 11
    assert 0 <= body['probability'] <= 1
    assert body['threshold'] == threshold


def test_alert_matches_threshold():
    body = client.post('/predict', json=BODY).json()
    assert body['alert'] == (body['probability'] >= threshold)


def test_short_history_rejected():
    short = {**BODY, 'readings': BODY['readings'][:10]}
    assert client.post('/predict', json=short).status_code == 422


def test_wrong_sensor_count_rejected():
    bad = copy.deepcopy(BODY)
    bad['readings'][0]['sensors'] = [500.0] * 20
    assert client.post('/predict', json=bad).status_code == 422


def test_wrong_op_settings_count_rejected():
    bad = copy.deepcopy(BODY)
    bad['readings'][0]['op_settings'] = [0.0, 0.0]
    assert client.post('/predict', json=bad).status_code == 422


def test_non_consecutive_cycles_rejected():
    bad = copy.deepcopy(BODY)
    bad['readings'][5]['cycle'] = 20
    assert client.post('/predict', json=bad).status_code == 422


def test_invalid_engine_id_rejected():
    bad = {**BODY, 'engine_id': 0}
    assert client.post('/predict', json=bad).status_code == 422