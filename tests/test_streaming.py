import json

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import PredictRequest, Reading, predict
from src.streaming.consumer import WINDOW, append_reading, build_features, handle, load_history
from src.streaming.scoring import NEED, load_scorer, prediction_key, window_ready

scorer = load_scorer()


def message(unit_id, cycle):
    """Показания меняются от цикла к циклу, чтобы std и delta были ненулевыми."""
    return {'unit_id': unit_id, 'cycle': cycle,
            'op_settings': [0.001 * cycle, 0.0002, 100.0],
            'sensors': [500.0 + i + 0.5 * cycle * (i % 3) for i in range(21)]}


class FakeRedis:
    def __init__(self, data=None):
        self.data = data or {}

    def get(self, key):
        return self.data.get(key)


def test_window_keeps_last_cycles_and_skips_duplicates():
    hist = []
    for c in range(1, 15):
        assert append_reading(hist, c, [float(c)] * 21)
    assert len(hist) == WINDOW
    assert hist[0]['cycle'] == 15 - WINDOW
    assert not append_reading(hist, 14, [999.0] * 21)   # повторная доставка
    assert not append_reading(hist, 3, [999.0] * 21)    # старый цикл
    assert build_features(hist)['sensor_7_mean_5'] == 12.0   # (10+11+12+13+14)/5


def test_no_prediction_until_window_is_full():
    hist = []
    for c in range(1, NEED):
        feats, pred = handle(message(1, c), hist, scorer)
        assert pred is None and 'sensor_7_mean_5' in feats
    _, pred = handle(message(1, NEED), hist, scorer)
    assert pred['cycle'] == NEED and 0 <= pred['probability'] <= 1
    assert pred['alert'] == (pred['probability'] >= scorer.threshold)


def test_duplicate_message_is_skipped():
    hist = []
    handle(message(1, 1), hist, scorer)
    assert handle(message(1, 1), hist, scorer) is None
    assert len(hist) == 1


def test_gap_in_cycles_blocks_prediction():
    hist = []
    for c in list(range(1, 8)) + list(range(9, 14)):   # цикл 8 потерян
        _, pred = handle(message(1, c), hist, scorer)
    assert not window_ready(hist) and pred is None


def test_stream_matches_api():
    """Поток и /predict дают одну вероятность на одних и тех же показаниях."""
    hist = []
    for c in range(1, 31):
        _, pred = handle(message(7, c), hist, scorer)
    req = PredictRequest(engine_id=7, readings=[
        Reading(cycle=c, op_settings=message(7, c)['op_settings'], sensors=message(7, c)['sensors'])
        for c in range(1, 31)])
    assert pred['cycle'] == 30
    assert pred['probability'] == pytest.approx(predict(req).probability, abs=1e-9)


def test_window_survives_restart():
    """Окно, сохранённое в Redis, после перезапуска даёт тот же прогноз, что и без перезапуска."""
    full = []
    for c in range(1, 21):
        _, expected = handle(message(3, c), full, scorer)

    part = []
    for c in range(1, 16):
        handle(message(3, c), part, scorer)
    restored = load_history(FakeRedis({'history:test_fd001:3': json.dumps(part)}), 3)
    for c in range(16, 21):
        _, got = handle(message(3, c), restored, scorer)
    assert got == expected


def test_old_history_format_is_dropped():
    old = json.dumps([{'cycle': 1, 'sensors': [1.0] * 21}])
    assert load_history(FakeRedis({'history:test_fd001:1': old}), 1) == []
    assert load_history(FakeRedis(), 1) == []


def test_api_returns_stream_prediction(monkeypatch):
    stored = {'cycle': 42, 'probability': 0.93, 'threshold': 0.87, 'alert': True}
    monkeypatch.setattr(api_main, 'get_redis',
                        lambda: FakeRedis({prediction_key(5): json.dumps(stored)}))
    client = TestClient(api_main.app)
    r = client.get('/engines/5/prediction')
    assert r.status_code == 200
    assert r.json() == {'engine_id': 5, **stored}
    assert client.get('/engines/6/prediction').status_code == 404
    assert 'stream_prediction_reads_total 1' in client.get('/metrics').text


def test_api_reports_redis_outage(monkeypatch):
    class Down:
        def get(self, key):
            raise api_main.redis.ConnectionError('нет соединения')

    monkeypatch.setattr(api_main, 'get_redis', lambda: Down())
    assert TestClient(api_main.app).get('/engines/5/prediction').status_code == 503
