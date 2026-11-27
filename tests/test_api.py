from fastapi.testclient import TestClient

from api.main import app

BODY = {
    'engine_id': 1,
    'readings': [{'cycle': c, 'op_settings': [0.0, 0.0, 100.0], 'sensors': [500.0] * 21}
                 for c in range(1, 12)],
}


def test_health():
    assert TestClient(app).get('/health').json() == {'status': 'ok'}


def test_predict_ok():
    r = TestClient(app).post('/predict', json=BODY)
    assert r.status_code == 200
    assert 0 <= r.json()['probability'] <= 1


def test_short_history_rejected():
    short = {**BODY, 'readings': BODY['readings'][:10]}
    assert TestClient(app).post('/predict', json=short).status_code == 422